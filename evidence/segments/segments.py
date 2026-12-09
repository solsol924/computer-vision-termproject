import os,sys,csv,itertools,time,concurrent.futures as cf
from pathlib import Path
import numpy as np, cv2 as cv, torch, mediapipe as mp
from mediapipe.tasks.python import BaseOptions,vision
cv.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
root=Path(sys.argv[1]); modeldir=Path(sys.argv[2]).resolve();sys.path.insert(0,str(modeldir))
from realtime_lstm_test import HandWashLSTM,RealtimeFeatureExtractor
net=HandWashLSTM();net.load_state_dict(torch.load(modeldir/'models_exp/lstm_CondA_Public.pt',map_location='cpu',weights_only=True));net.eval()
task=(modeldir/'hand_landmarker.task').read_bytes()
out=Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
def inspect(path):
 id=path.name.split('_')[0]
 with open(path,encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
 cap=cv.VideoCapture(str(path).replace('labels.csv','laptop.mp4'))
 assert cap.isOpened() and int(cap.get(cv.CAP_PROP_FRAME_COUNT))==len(r)
 results=[]
 for label,rows in itertools.groupby(r,key=lambda x:int(x['label'])):
  group=list(rows)
  if label<1:continue
  start=int(group[(len(group)-30)//2]['frame'])
  cap.set(cv.CAP_PROP_POS_FRAMES,start)
  assert int(cap.get(cv.CAP_PROP_POS_FRAMES))==start
  opts=vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=task),running_mode=vision.RunningMode.VIDEO,num_hands=2)
  features=RealtimeFeatureExtractor(); seq=[]; detected=0
  with vision.HandLandmarker.create_from_options(opts) as d:
   for i in range(start,start+30):
    ok,frame=cap.read();assert ok and int(r[i]['label'])==label
    if i==start+15 and id in ('p11','p21','p31'):cv.imwrite(str(out/(id+'_'+str(label)+'.jpg')),frame)
    im=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv.cvtColor(frame,cv.COLOR_BGR2RGB))
    res=d.detect_for_video(im,round(float(r[i]['time_s'])*1000))
    pts=np.zeros((2,21,3),np.float32)
    for side,points in zip(res.handedness,res.hand_landmarks):
     pts[int(side[0].category_name!='Left')]=[[p.x,p.y,p.z]for p in points]
    detected+=int(pts.any());seq.append(features.extract_frame_feature(pts))
  with torch.inference_mode():probs=net(torch.tensor(np.array(seq),dtype=torch.float32).unsqueeze(0)).softmax(1)[0].numpy()
  results.append([id,start,start+29,label,int(probs.argmax()),detected,*[round(float(m),7) for m in probs]])
 cap.release();print(id,[(a[3],a[4])for a in results],time.strftime('%H:%M:%S'),flush=True)
 return results
files=sorted(root.glob('p[1-3][1-5]_*_labels.csv'));assert len(files)==15
with cf.ThreadPoolExecutor(max_workers=3) as ex:
 rows=sum(list(ex.map(inspect,files)),[])
with (out/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
 wr=csv.writer(f);wr.writerow(['clip','frame_start','frame_end','label','pred','frames_with_hand']+['p'+str(k) for k in range(7)]);wr.writerows(rows)
mat=np.zeros((6,7),int)
for row in rows:mat[row[3]-1,row[4]]+=1
assert (mat.sum(axis=1)==15).all()
np.savetxt(out/'counts.csv',mat,fmt='%d',delimiter=',');print(mat,flush=True)

