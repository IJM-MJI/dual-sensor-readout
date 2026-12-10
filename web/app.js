var appState={calibrated:false,calMode:false,captured:false,camReady:false,circleRegistration:null,
  displayEnhanced:false,manualROI:null,roiMode:false,initialPhoto:null,epoch:0};

function setDisplayEnhancement(enabled){
  appState.displayEnhanced=!!enabled;
  var image=document.getElementById('capturedImg');
  var button=document.getElementById('enhanceBtn');
  image.classList.toggle('display-enhanced',appState.displayEnhanced);
  button.classList.toggle('active',appState.displayEnhanced);
  button.textContent=appState.displayEnhanced?'Color view: enhanced':'Color view: original';
}

function toggleDisplayEnhancement(){
  setDisplayEnhancement(!appState.displayEnhanced);
}

function saveCal(feat){
  appState.circleRegistration=feat._circleRegistration||null;
  appState.calibrated=true;
  updateCalUI();
}

function clearCal(){
  appState.epoch++;appState.initialPhoto=null;
  appState.calibrated=false;
  appState.circleRegistration=null;
  appState.manualROI=null;
  updateCalUI();

  appState.captured=false;
  document.getElementById('capturedImg').style.display='none';
  setDisplayEnhancement(false);
  document.getElementById('enhanceBtn').classList.add('hidden');
  document.getElementById('dbgCvs').style.display='none';
  document.getElementById('retakeBtn').classList.add('hidden');
  document.getElementById('resArea').classList.add('hidden');
  document.getElementById('dbg').textContent='';
  if(typeof vid!=='undefined'&&vid) vid.style.display='block';

  var co=document.getElementById('calOverlay');if(co) co.style.display='';
  document.getElementById('calBar').style.display='none';
  var sb=document.getElementById('shutterBtn');
  sb.classList.add('hidden');
  sb.style.opacity='0.3';sb.style.pointerEvents='none';
  var cs=document.getElementById('calShutterBtn');
  if(cs){
    cs.classList.remove('hidden');
    var live=(typeof appState.camReady!=='undefined')&&appState.camReady;
    cs.style.opacity=live?'1':'0.3';
    cs.style.pointerEvents=live?'auto':'none';
  }
  clearROI();
  if(typeof resumeCam==='function') resumeCam();
}

function updateCalUI(){
  var st=document.getElementById('calStatus');
  var btn=document.getElementById('calBtn');
  var clr=document.getElementById('calClearBtn');
  if(appState.calibrated){
    st.textContent='Calibrated';
    st.className='cal-status active';
    btn.textContent='Re-calibrate';
    clr.classList.remove('hidden');
  }else{
    st.textContent='Not appState.calibrated';
    st.className='cal-status';
    btn.textContent='Calibrate';
    clr.classList.add('hidden');
  }
}

function startCal(){
  clearCal();
}

var SC={no_sensor:'#999',initial:'#66bb6a',H2_only:'#ef5350',H2O_only:'#42a5f5',simultaneous:'#8e5ad7',undecided:'#ff9800'};
var SN={no_sensor:'No Sensor Detected',initial:'Initial',H2_only:'H2-only Response',
    H2O_only:'H2O-only Response',simultaneous:'Simultaneous Response',undecided:'Uncertain / Retake'};
var SM={no_sensor:['Sensor not found','#999'],initial:['No strong response','#66bb6a'],
    H2_only:['Experimental H2 response — not a safety alarm','#ef5350'],
    H2O_only:['High-humidity response detected','#42a5f5'],
    simultaneous:['H2 and high-humidity responses detected','#8e5ad7'],
    undecided:['Reading unavailable - align and retake','#ff9800']};

var lastResultText='';
function showResult(r){
  document.getElementById('resArea').classList.remove('hidden');
  document.getElementById('sDot').style.background=SC[r.state]||'#999';
  document.getElementById('sName').textContent=SN[r.state]||r.state;
  document.getElementById('sConf').innerHTML='';
  var h2E=document.getElementById('h2Val'),rhE=document.getElementById('rhVal');
  var blank=r.state==='no_sensor'?'-':'Uncertain';
  h2E.textContent=r.h2Quant?r.h2Quant.text+'% H₂':blank;
  h2E.style.color=r.h2?'#ef5350':'#222';
  rhE.textContent=r.rhQuant?r.rhQuant.text+'% RH':blank;
  rhE.style.color=r.state==='no_sensor'?'#999':(r.rhQuant?'#222':'#ff9800');
  lastResultText=(SN[r.state]||r.state)+' | '+h2E.textContent+' | '+rhE.textContent;
  var msg=SM[r.state]||['Unknown','#999'];
  document.getElementById('stDot').style.background=msg[1];
  document.getElementById('stTxt').textContent=msg[0];
  document.getElementById('stTxt').style.color=msg[1];
}
function copyResult(){
  if(lastResultText){
    navigator.clipboard.writeText(lastResultText).then(function(){
      var b=document.getElementById('copyBtn');
      b.textContent='Copied!';setTimeout(function(){b.textContent='Copy Result';},1500);
    }).catch(function(){});
  }
}

function coverTransform(sourceWidth,sourceHeight,displayWidth,displayHeight){
  var scale=Math.max(displayWidth/Math.max(sourceWidth,1),
    displayHeight/Math.max(sourceHeight,1));
  return{scale:scale,
    offsetX:(displayWidth-sourceWidth*scale)/2,
    offsetY:(displayHeight-sourceHeight*scale)/2};
}

function saveROI(){
  updateROIUI();
}

function clearROI(){
  appState.manualROI=null;
  appState.roiMode=false;
  updateROIUI();
  document.getElementById('roiGuide').style.display='none';
  document.getElementById('roiOverlay').style.display='none';
  document.getElementById('roiSliderWrap').classList.add('hidden');
}

function updateROIUI(){
  var st=document.getElementById('roiStatus');
  var btn=document.getElementById('roiBtn');
  var clr=document.getElementById('roiClearBtn');
  if(appState.manualROI){
    st.textContent='ROI: Manual ('+Math.round(appState.manualROI.rPct)+'%)';
    btn.textContent='Re-set ROI';
    btn.className='roi-btn set';
    clr.classList.remove('hidden');
    drawROIOverlay();
  }else{
    st.textContent='ROI: Auto (HoughCircles)';
    btn.textContent='Set ROI';
    btn.className='roi-btn';
    clr.classList.add('hidden');
  }
}

function startROI(){
  appState.roiMode=true;
  document.getElementById('roiBtn').textContent='Tap sensor center';
  document.getElementById('roiBtn').className='roi-btn active';
  document.getElementById('roiGuide').style.display='block';
  document.getElementById('roiSliderWrap').classList.remove('hidden');
}

function drawROIOverlay(){
  if(!appState.manualROI) return;
  var oc=document.getElementById('roiOverlay');
  var wrap=document.getElementById('camWrap');
  var ww=wrap.clientWidth, wh=wrap.clientHeight;
  var dpr=window.devicePixelRatio||1;
  oc.width=Math.round(ww*dpr); oc.height=Math.round(wh*dpr);
  oc.style.display='block';
  var ox=oc.getContext('2d');
  ox.setTransform(dpr,0,0,dpr,0,0);
  ox.clearRect(0,0,ww,wh);
  var fit=coverTransform(cvs.width,cvs.height,ww,wh);
  var cx=appState.manualROI.cx*cvs.width*fit.scale+fit.offsetX;
  var cy=appState.manualROI.cy*cvs.height*fit.scale+fit.offsetY;
  var r=appState.manualROI.rPct/100*Math.min(cvs.width,cvs.height)*fit.scale;
  ox.strokeStyle='rgba(0,255,0,0.8)';ox.lineWidth=2;
  ox.beginPath();ox.arc(cx,cy,r,0,Math.PI*2);ox.stroke();
  ox.strokeStyle='rgba(0,255,0,0.4)';ox.lineWidth=1;
  ox.beginPath();ox.moveTo(cx-r,cy);ox.lineTo(cx+r,cy);ox.stroke();
  ox.beginPath();ox.moveTo(cx,cy-r);ox.lineTo(cx,cy+r);ox.stroke();
}

document.getElementById('roiGuide').addEventListener('click',function(e){
  if(!appState.roiMode) return;
  var rect=this.getBoundingClientRect();
  var fit=coverTransform(cvs.width,cvs.height,rect.width,rect.height);
  var x=((e.clientX-rect.left)-fit.offsetX)/Math.max(fit.scale*cvs.width,1);
  var y=((e.clientY-rect.top)-fit.offsetY)/Math.max(fit.scale*cvs.height,1);
  x=Math.max(0,Math.min(1,x));y=Math.max(0,Math.min(1,y));
  var rVal=parseInt(document.getElementById('roiSlider').value);
  appState.manualROI={cx:x,cy:y,rPct:rVal};
  saveROI();
  drawROIOverlay();
});

function updateROIRadius(val){
  document.getElementById('roiRadLabel').textContent=val+'%';
  if(appState.manualROI){
    appState.manualROI.rPct=parseInt(val);
    saveROI();
    drawROIOverlay();
  }
}

var vid=document.getElementById('vid');
var cvs=document.getElementById('cvs');
var ctx2d=cvs.getContext('2d');

function enableShutter(){
  appState.camReady=true;
  var sm=document.getElementById('stabilizeMsg');
  if(sm) sm.style.display='none';
  var cs=document.getElementById('calShutterBtn');
  if(cs&&!appState.calibrated){cs.style.opacity='1';cs.style.pointerEvents='auto';}
  var sb=document.getElementById('shutterBtn');
  if(appState.calibrated){sb.style.opacity='1';sb.style.pointerEvents='auto';}
}
function doCalCapture(){
  if(!appState.camReady) return;
  appState.calMode=true;
  document.getElementById('calShutterBtn').classList.add('hidden');
  capture();
}
function initCam(){
  if(vid.srcObject){
    vid.srcObject.getTracks().forEach(function(t){t.stop();});
    vid.srcObject=null;
  }
  navigator.mediaDevices.getUserMedia({
    video:{facingMode:'environment',width:{ideal:1280},height:{ideal:960}}
  }).then(function(stream){
    vid.srcObject=stream; vid.play();
    appState.camReady=false;
    var sb=document.getElementById('shutterBtn');
    sb.style.opacity='0.3';sb.style.pointerEvents='none';
    var sm=document.getElementById('stabilizeMsg');
    if(sm) sm.style.display='';
    setTimeout(enableShutter,500);
  }).catch(function(e){
    document.getElementById('dbg').textContent='Camera: '+e.message;
  });
}
function resumeCam(){
  if(appState.captured) return;
  var alive=vid.srcObject&&vid.srcObject.getTracks().some(function(t){return t.readyState==='live';});
  if(!alive){
    initCam();
  }else{
    vid.play().catch(function(){});
  }
}
document.addEventListener('visibilitychange',function(){if(!document.hidden) resumeCam();});
window.addEventListener('pageshow',function(){resumeCam();});
window.addEventListener('focus',function(){resumeCam();});

function waitForVideoFrame(){
  return new Promise(function(resolve){
    if(typeof vid.requestVideoFrameCallback==='function'){
      vid.requestVideoFrameCallback(function(){resolve();});
    }else{
      setTimeout(resolve,34);
    }
  });
}
function snapshotVideoFrame(width,height){
  ctx2d.globalAlpha=1.0;
  ctx2d.drawImage(vid,0,0,width,height);
  return new Uint8ClampedArray(ctx2d.getImageData(0,0,width,height).data);
}
function writeThreeFrameMedian(frames,width,height){
  var output=ctx2d.createImageData(width,height),dst=output.data;
  var first=frames[0],second=frames[1],third=frames[2];
  for(var i=0;i<dst.length;i+=4){
    for(var channel=0;channel<3;channel++){
      var a=first[i+channel],b=second[i+channel],c=third[i+channel];
      dst[i+channel]=a+b+c-Math.min(a,b,c)-Math.max(a,b,c);
    }
    dst[i+3]=255;
  }
  ctx2d.putImageData(output,0,0);
}
async function capture(){
  if(appState.captured||!appState.camReady) return;
  if(!appState.calibrated&&!appState.calMode){
    document.getElementById('dbg').textContent='Load the matching initial image first (H2 0%)';
    return;
  }
  var vw=vid.videoWidth, vh=vid.videoHeight;
  if(!vw||!vh) return;
  appState.captured=true;
  document.getElementById('shutterBtn').classList.add('hidden');
  document.getElementById('procOverlay').classList.remove('hidden');
  cvs.width=vw; cvs.height=vh;
  var procText=document.getElementById('procText');
  if(procText) procText.textContent='Capturing photo...';
  try{
    var frames=[snapshotVideoFrame(vw,vh)];
    await waitForVideoFrame();frames.push(snapshotVideoFrame(vw,vh));
    await waitForVideoFrame();frames.push(snapshotVideoFrame(vw,vh));
    writeThreeFrameMedian(frames,vw,vh);
    if(procText) procText.textContent='Analyzing photo...';
    finishCapture();
  }catch(error){
    appState.captured=false;
    document.getElementById('procOverlay').classList.add('hidden');
    if(appState.calibrated)document.getElementById('shutterBtn').classList.remove('hidden');
    document.getElementById('dbg').textContent='Burst capture error: '+error.message;
  }
}
function openTestImage(){
  if(appState.captured)retake();
  var input=document.getElementById('testImageInput');
  input.value='';input.click();
}
function loadTestImage(input){
  var file=input.files&&input.files[0];if(!file||appState.captured)return;
  var reader=new FileReader();
  reader.onload=function(){
    var image=new Image();
    image.onload=function(){
      appState.calMode=!appState.calibrated;
      appState.captured=true;
      document.getElementById('shutterBtn').classList.add('hidden');
      document.getElementById('calShutterBtn').classList.add('hidden');
      document.getElementById('procOverlay').classList.remove('hidden');
      cvs.width=image.naturalWidth;cvs.height=image.naturalHeight;
      ctx2d.globalAlpha=1;ctx2d.drawImage(image,0,0);
      finishCapture();
    };
    image.onerror=function(){document.getElementById('dbg').textContent='Could not read selected image.';};
    image.src=reader.result;
  };
  reader.readAsDataURL(file);
}
function finishCapture(){
  var pairPhoto=cvs.toDataURL('image/png');
  var url=cvs.toDataURL('image/jpeg',0.92);
  setDisplayEnhancement(false);
  document.getElementById('capturedImg').src=url;
  document.getElementById('capturedImg').style.display='block';
  document.getElementById('roiOverlay').style.display='none';
  vid.style.display='none';
  document.getElementById('retakeBtn').classList.remove('hidden');
  document.getElementById('enhanceBtn').classList.remove('hidden');
  setTimeout(async function(){
    var requestToken=appState.epoch;
    try{
      pairPhoto=await preparePairPhoto(pairPhoto,requestToken);
      var r=processFrame();
      r=await pythonLocateRecovery(r,pairPhoto,requestToken);
      if(requestToken!==appState.epoch)return;
      if(appState.calMode&&r.state!=='no_sensor'){
        var f=r._raw;
        saveCal(f);
        appState.initialPhoto=pairPhoto;
        appState.calMode=false;
        document.getElementById('calBtn').style.background='#2196F3';
        document.getElementById('dbg').textContent='Calibrated! ROI geometry locked for this aligned run.';
        document.getElementById('procOverlay').classList.add('hidden');
        var co=document.getElementById('calOverlay');if(co) co.style.display='none';
        document.getElementById('calBar').style.display='';
        var cs2=document.getElementById('calShutterBtn');
        if(cs2) cs2.classList.add('hidden');
        var sb=document.getElementById('shutterBtn');
        sb.classList.remove('hidden');
        sb.style.opacity='1';sb.style.pointerEvents='auto';
        retake();
        return;
      }
      await pythonReading(r,pairPhoto,requestToken);
      if(requestToken!==appState.epoch)return;
      showResult(r);
      showPythonValues(r);
      drawDebugOverlay(r);
      document.getElementById('dbg').textContent=r.dbg||'';
    }catch(e){
      if(requestToken!==appState.epoch)return;
      document.getElementById('dbg').textContent='Processing error: '+e.message+' '+e.stack;
      showResult({state:'undecided',dbg:'Processing error: '+e.message});
    }
    if(requestToken===appState.epoch)document.getElementById('procOverlay').classList.add('hidden');
  },100);
}

function retake(){
  appState.epoch++;
  appState.captured=false;
  setDisplayEnhancement(false);
  document.getElementById('capturedImg').style.display='none';
  document.getElementById('dbgCvs').style.display='none';
  vid.style.display='block';
  document.getElementById('retakeBtn').classList.add('hidden');
  document.getElementById('enhanceBtn').classList.add('hidden');
  document.getElementById('resArea').classList.add('hidden');
  document.getElementById('dbg').textContent='';
  if(appState.calibrated){
    document.getElementById('shutterBtn').classList.remove('hidden');
    document.getElementById('shutterBtn').style.opacity='1';
    document.getElementById('shutterBtn').style.pointerEvents='auto';
  }
  if(appState.manualROI) drawROIOverlay();
  resumeCam();
}

function processFrame(context){
  context=context||{calibrated:appState.calibrated,circleRegistration:appState.circleRegistration,
    manualROI:appState.manualROI,presenceEvidence:null};
  var src=cv.imread(cvs);
  var maxP=480;
  var sc=Math.max(src.rows,src.cols)>maxP?maxP/Math.max(src.rows,src.cols):1;
  var proc=new cv.Mat();
  if(sc<1) cv.resize(src,proc,new cv.Size(Math.round(src.cols*sc),Math.round(src.rows*sc)));
  else src.copyTo(proc);
  src.delete();
  var result=locateSensor(proc,context);
  result._scale=sc;
  proc.delete();
  return result;
}

function drawDebugOverlay(r){
  var g=r._dbgGeo;
  if(!g) return;
  var sc=r._scale||1;
  var inv=1/sc;
  var imgEl=document.getElementById('capturedImg');
  var dc=document.getElementById('dbgCvs');
  var wrap=document.getElementById('camWrap');
  var displayWidth=wrap.clientWidth,displayHeight=wrap.clientHeight;
  var dpr=window.devicePixelRatio||1;
  dc.width=Math.round(displayWidth*dpr);dc.height=Math.round(displayHeight*dpr);
  dc.style.display='block';
  var dx=dc.getContext('2d');
  dx.setTransform(dpr,0,0,dpr,0,0);
  dx.clearRect(0,0,displayWidth,displayHeight);
  var fit=coverTransform(cvs.width,cvs.height,displayWidth,displayHeight);
  var circleX=g.cx*inv*fit.scale+fit.offsetX;
  var circleY=g.cy*inv*fit.scale+fit.offsetY;
  var circleR=g.r*inv*fit.scale;
  var innerCircleR=g.innerR*inv*fit.scale;

  dx.strokeStyle='rgba(255,0,0,0.8)';dx.lineWidth=3;
  dx.beginPath();dx.arc(circleX,circleY,circleR,0,Math.PI*2);dx.stroke();
  dx.strokeStyle='rgba(255,255,0,0.7)';dx.lineWidth=2;
  dx.beginPath();dx.arc(circleX,circleY,innerCircleR,0,Math.PI*2);dx.stroke();

}

function onReady(){
  document.getElementById('loadingScreen').classList.add('hidden');
  document.getElementById('app').classList.remove('hidden');
  initCam();
}
var scr=document.createElement('script');
scr.src='/trial-opencv.js';
scr.async=true;
scr.onload=function(){
  if(typeof cv!=='undefined'){
    if(cv.Mat) onReady();
    else if(cv.then) cv.then(function(o){cv=o;onReady();});
    else cv['onRuntimeInitialized']=onReady;
  }
};
scr.onerror=function(){
  document.getElementById('loadingScreen').innerHTML=
    '<p style="color:#f44336;padding:40px">Failed to load OpenCV.js<br>Check internet</p>';
};
document.head.appendChild(scr);

async function preparePairPhoto(photo, token){
  if(appState.calMode || !appState.initialPhoto)return photo;
  const response=await fetch('/api/align-photo-pair',{
    method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({initial:appState.initialPhoto.split(',')[1],reaction:photo.split(',')[1]})
  });
  if(!response.ok)throw Error('Photo alignment server unreachable: '+response.status);
  const answer=await response.json();
  if(token!==appState.epoch)throw Error('Photo request cancelled.');
  if(answer.status!=='ok')throw Error(answer.reason||'Photo alignment failed');
  window.lastPairGeometry=answer.geometry;
  if(!answer.reaction)return photo;
  const normalized='data:image/png;base64,'+answer.reaction;
  const image=new Image();image.src=normalized;await image.decode();
  if(token!==appState.epoch)throw Error('Photo request cancelled.');
  cvs.width=image.naturalWidth;cvs.height=image.naturalHeight;
  ctx2d.drawImage(image,0,0);
  return normalized;
}

async function pythonReading(r,photo,token){
  if(r.state==='no_sensor')return;
  var route='auto';
  r.h2Quant=null;r.rhQuant=null;r.h2SimPending=false;r.rhSimPending=false;
  document.getElementById('resArea').classList.add('hidden');
  if(!appState.initialPhoto)throw Error('Retake the initial photograph.');
  var response=await fetch('/api/read-pair-h2-consensus',{
    method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({condition:route,state_hint:r.state,evaluation_case_id:window.trialEvaluationCaseId||null,evaluation_mode:window.trialEvaluationMode||null,initial:appState.initialPhoto.split(',')[1],reaction:photo.split(',')[1]})
  });
  if(!response.ok)throw Error('Python reader server unreachable: '+response.status);
  var answer=await response.json();
  if(token!==appState.epoch)return;
  r.pythonReading=answer;r.pythonRoute=answer.route||route;
  if(answer.status!=='ok'){
    r.pythonError=answer.reason||'Photo reading failed';
    r.dbg=(r.dbg||'')+' · '+r.pythonError;
    return;
  }
  route=answer.route;r.state=answer.state;r.h2=r.state==='H2_only'||r.state==='simultaneous';r.rh=r.state==='H2O_only'||r.state==='simultaneous';
  r.h2Quant={text:String(answer.h2_stage),outside:false};
  r.rhQuant={text:answer.rh_band,outside:false};
  r.dbg=(r.dbg||'')+' · Python '+route+(answer.details.model_sha256?' · '+answer.details.model_sha256.slice(0,12):'');
}
function showPythonValues(r){
  if(r.state==='no_sensor')return;
  var h2=document.getElementById('h2Val'),rh=document.getElementById('rhVal');
  if(r.pythonError){
    h2.textContent='Unreadable';rh.textContent='Unreadable';document.getElementById('stTxt').textContent=r.pythonError;
    lastResultText=(SN[r.state]||r.state)+' | '+h2.textContent+' | '+rh.textContent;
    return;
  }
  if(r.state==='undecided')return;
  if(r.state==='initial'){
    h2.textContent='0% H₂';
    if(r.pythonReading&&r.pythonReading.rh_band)rh.textContent=r.pythonReading.rh_band+'% RH';
    lastResultText=(SN[r.state]||r.state)+' | '+h2.textContent+' | '+rh.textContent;
    return;
  }
  var answer=r.pythonReading;
  if(!answer)return;
  h2.textContent=answer.h2_stage+'% H₂';
  rh.textContent=answer.rh_band+'% RH';
  document.getElementById('stTxt').textContent='Automatic state · Python concentration reading (research use)';
  lastResultText=(SN[r.state]||r.state)+' | '+h2.textContent+' | '+rh.textContent;
}
async function pythonLocateRecovery(r,photo,token){
  if(r.state!=='no_sensor'||appState.manualROI)return r;
  try{
    var g=r._dbgGeo;
    var hint=g&&g.w&&g.h?{cx:g.cx/g.w,cy:g.cy/g.h,rPct:100*g.r/Math.min(g.w,g.h)}:null;
    var response=await fetch('/api/locate-sensor',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({initial:photo.split(',')[1],circle_hint:hint})});
    if(!response.ok)return r;
    var found=await response.json();
    if(token!==appState.epoch||found.status!=='ok'||found.quarter_turns!==0)return r;
    var retried=processFrame({calibrated:appState.calibrated,circleRegistration:appState.circleRegistration,
      manualROI:found.circle,presenceEvidence:found.symbol_presence||null});
    retried.roiRecovery={before:r.dbg,beforeGeometry:r._dbgGeo||null,
      beforePresence:r._presence||null,afterGeometry:retried._dbgGeo?
        {cx:retried._dbgGeo.cx,cy:retried._dbgGeo.cy,r:retried._dbgGeo.r,w:retried._dbgGeo.w,h:retried._dbgGeo.h}:null,
      afterPresence:retried._presence||null,circle:found.circle,
      isolatedPresence:found.symbol_presence||null,rectangles:found.rectangles||null,
      roiSource:found.roi_source||'automatic-circle',
      recovered:retried.state!=='no_sensor'};
    return retried.state==='no_sensor'?Object.assign(r,{roiRecovery:retried.roiRecovery}):retried;
  }catch(error){return r;}
}
