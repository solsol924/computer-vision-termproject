import {Features,status} from "./features.mjs";
import {Round} from "./round.mjs";
const visionBase="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const ortBase="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const button=document.getElementById("cameraButton");
const video=document.createElement("video");
video.playsInline=true;video.muted=true;video.autoplay=true;
const frame=document.createElement("canvas"), ctx=frame.getContext("2d");
let stream,detector,network,ort,round,features,lastTime,lastVideo,active=0;
function release(){
  active++;
  stream?.getTracks().forEach(t=>t.stop());
  stream=null;video.srcObject=null;
}
function reset(){
  release();round=new Round();features=new Features();lastTime=null;lastVideo=-1;
  render({phase:"idle"});clearPreview("카메라를 켜주세요");setConn(false,"카메라 대기");
  button.hidden=false;button.disabled=false;button.textContent="카메라 켜기";
}
async function loadModels(){
  const [{FilesetResolver,HandLandmarker},runtime]=await Promise.all([import(visionBase+"/vision_bundle.mjs"),import(ortBase+"ort.wasm.min.mjs")]);
  ort=runtime;ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=ortBase;
  if(!detector)detector=await HandLandmarker.createFromOptions(await FilesetResolver.forVisionTasks(visionBase+"/wasm"),{baseOptions:{modelAssetPath:"./hand_landmarker.task"},runningMode:"VIDEO",numHands:2});
  network??=await ort.InferenceSession.create("./model.onnx",{executionProviders:["wasm"]});
}
function fail(id,message){
  if(id!==active)return;
  reset();setText($("readyHint"),message);button.textContent="다시 연결하기";
}
async function tick(id){
  if(active!==id)return;
  try{
    if(video.readyState>=2 && lastVideo!==video.currentTime){
      lastVideo=video.currentTime;
      const now=performance.now(),gap=lastTime==null?0:(now-lastTime)/1000;lastTime=now;
      const width=video.videoWidth,height=video.videoHeight;
      if(frame.width!==width || frame.height!==height){frame.width=width;frame.height=height;}
      ctx.setTransform(-1,0,0,1,width,0);ctx.drawImage(video,0,0,width,height);
      const result=detector.detectForVideo(frame,now);
      const hands=[null,null],scores=[0,0];
      result.landmarks.forEach((points,i)=>{
        const category=result.handedness[i][0],side=category.categoryName==="Left"?0:1;
        hands[side]=points.map(p=>[p.x,p.y,p.z]);scores[side]=category.score;
      });
      let state;
      if(round.phase==="idle"){
        const prepare=round.prepare(hands.map((h,i)=>status(h,scores[i],i,height/width)),now/1000);
        state={phase:round.phase,prepare};
      } else{
        const window=features.append(hands);
        let probs=[1,0,0,0,0,0,0];
        if(window){
          const output=await network.run({frames:new ort.Tensor("float32",window,[1,30,275])});
          if(id!==active)return;
          const logits=Array.from(output.logits.data),peak=Math.max(...logits);
          const exp=logits.map(x=>Math.exp(x-peak)),sum=exp.reduce((a,b)=>a+b);
          probs=exp.map(x=>x/sum);
        }
        state=round.update(probs,hands.some(Boolean),gap);
      }
      render({...state,hands});
      if(round.phase==="finished"){release();return;}
      const canvas=previewContext.canvas;
      if(canvas.width!==width || canvas.height!==height){canvas.width=width;canvas.height=height;}
      previewContext.drawImage(frame,0,0);drawTracking(canvas);camera.classList.add("live");
    }
    requestAnimationFrame(()=>tick(id));
  }catch(e){console.error(e);fail(id,"손 인식이 끊겼어요. 카메라를 다시 연결해주세요.");}
}
button.onclick=async()=>{
  if(button.disabled)return;
  button.disabled=true;
  const id=++active;
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw Error("secure");
    const opened=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:"user"},width:{ideal:640},height:{ideal:480},frameRate:{ideal:30}}});
    if(active!==id){opened.getTracks().forEach(t=>t.stop());return;}
    stream=opened;video.srcObject=stream;await video.play();
    setText($("readyHint"),"손 인식을 준비하고 있어요.");button.textContent="준비 중…";
    await loadModels();if(active!==id)return;
    stream.getVideoTracks()[0].onended=()=>fail(id,"카메라 연결이 끊겼어요.");
    button.hidden=true;setConn(true,"카메라 연결됨");tick(id);
  }catch(e){
    console.error(e);
    fail(id,e.name==="NotAllowedError"?"브라우저에서 카메라를 허용해주세요.":e.message==="secure"?"HTTPS 주소로 열어주세요.":e.name==="NotFoundError"?"사용할 카메라를 찾지 못했어요.":"카메라와 인터넷 연결을 확인하고 다시 시도해주세요.");
  }
};
document.getElementById("againBtn").onclick=reset;
document.addEventListener("visibilitychange",()=>{if(document.hidden && (stream || button.disabled))reset();});
window.addEventListener("pagehide",release);
reset();
