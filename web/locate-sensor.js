'use strict';

var LOCATE={
  warm:{chroma:15,b:133},
  sampleStep:3,
  registrationAspectTolerance:.08,
  hough:{blur:9,sigma:2,dp:1.2,minDistance:.12,canny:80,votes:35,minRadius:.07,maxRadius:.60},
  tightCropRatio:1.35,
  central:{wide:{x:[.24,.76],y:[.15,.65]},tight:{x:[.18,.82],y:[.10,.78]},radius:[.13,.60]},
  flangeRadius:.43,
  compact:{maxRadius:.20,maxY:{wide:.38,tight:.55}},
  wideOuter:{radius:[.20,.28],maxY:.38,apertureFraction:.72},
  pair:{minBalance:.12,minCoverage:.018},
  tightLayout:{cx:.50,cy:.52,radius:.40,flangeFraction:.75,weight:.75},
  minBrightness:80,
  minPixels:100,
  flame:{maxSolidity:.80,minAspect:.6,maxAspect:1.7}
};

function noSensor(dbg,extra){
  return Object.assign({state:'no_sensor',dbg:dbg},extra||{});
}

function forDisc(w,h,cx,cy,radius,visit){
  var step=LOCATE.sampleStep;
  for(var dy=-radius;dy<=radius;dy+=step){
    for(var dx=-radius;dx<=radius;dx+=step){
      var px=cx+dx,py=cy+dy;
      if(px>=0&&px<w&&py>=0&&py<h&&dx*dx+dy*dy<=radius*radius)visit(px,py,dx,dy);
    }
  }
}

function isWarm(lab,px,py){
  var i=(py*lab.cols+px)*3,a=lab.data[i+1]-128,b=lab.data[i+2]-128;
  return Math.sqrt(a*a+b*b)>LOCATE.warm.chroma&&lab.data[i+2]>LOCATE.warm.b;
}

function flameShapeGate(src,bCx,bCy,bR){
  var mats=[];function T(m){mats.push(m);return m;}
  try{
    var w=src.cols,h=src.rows;
    var bgr=T(new cv.Mat());cv.cvtColor(src,bgr,cv.COLOR_RGBA2BGR);
    var lab=T(new cv.Mat());cv.cvtColor(bgr,lab,cv.COLOR_BGR2Lab);
    var d=lab.data,R=Math.round(bR*0.92),R2=R*R;
    var y1=Math.max(0,Math.round(bCy-R)),y2=Math.min(h,Math.round(bCy+R));
    var x1=Math.max(0,Math.round(bCx-R)),x2=Math.min(w,Math.round(bCx+R));
    var chromas=[],yy,xx,row,i,a,b,c;
    for(yy=y1;yy<y2;yy++){row=yy*w;for(xx=x1;xx<x2;xx++){var dx=xx-bCx,dy=yy-bCy;if(dx*dx+dy*dy>R2)continue;i=(row+xx)*3;a=d[i+1]-128;b=d[i+2]-128;chromas.push(Math.sqrt(a*a+b*b));}}
    if(chromas.length<200)return{present:true,reason:'few-px-skip'};
    chromas.sort(function(p,q){return p-q;});
    var cth=Math.max(16,chromas[Math.floor(chromas.length*0.88)]);
    var mask=T(cv.Mat.zeros(h,w,cv.CV_8UC1)),md=mask.data;
    for(yy=y1;yy<y2;yy++){row=yy*w;for(xx=x1;xx<x2;xx++){var dx2=xx-bCx,dy2=yy-bCy;if(dx2*dx2+dy2*dy2>R2)continue;i=(row+xx)*3;a=d[i+1]-128;b=d[i+2]-128;c=Math.sqrt(a*a+b*b);if(c>cth&&b>4&&a>-25)md[row+xx]=255;}}
    var k3=T(cv.Mat.ones(3,3,cv.CV_8U)),k7=T(cv.Mat.ones(7,7,cv.CV_8U));
    cv.morphologyEx(mask,mask,cv.MORPH_OPEN,k3);cv.morphologyEx(mask,mask,cv.MORPH_CLOSE,k7);
    var labels=T(new cv.Mat()),stats=T(new cv.Mat()),cents=T(new cv.Mat());
    var n=cv.connectedComponentsWithStats(mask,labels,stats,cents,8,cv.CV_32S);
    var amin=Math.max(120,0.0018*h*w),best=-1,bestA=0,comp,area,cxb,cyb;
    for(comp=1;comp<n;comp++){area=stats.intAt(comp,4);if(area<amin)continue;cxb=cents.doubleAt(comp,0);cyb=cents.doubleAt(comp,1);if(Math.sqrt((cxb-bCx)*(cxb-bCx)+(cyb-bCy)*(cyb-bCy))>0.85*bR)continue;if(area>bestA){bestA=area;best=comp;}}
    if(best<0)return{present:false,reason:'no-flame-blob'};
    var bl=stats.intAt(best,0),bt=stats.intAt(best,1),bw=stats.intAt(best,2),bh=stats.intAt(best,3);
    var blob=T(cv.Mat.zeros(h,w,cv.CV_8UC1)),bd=blob.data;
    for(yy=bt;yy<bt+bh;yy++){row=yy*w;for(xx=bl;xx<bl+bw;xx++){if(labels.intAt(yy,xx)===best)bd[row+xx]=255;}}
    var contours=T(new cv.MatVector()),hier=T(new cv.Mat());
    cv.findContours(blob,contours,hier,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE);
    if(contours.size()<1)return{present:false,reason:'no-contour'};
    var bi=0,ba=0,ci,ar;for(ci=0;ci<contours.size();ci++){ar=cv.contourArea(contours.get(ci));if(ar>ba){ba=ar;bi=ci;}}
    var cnt=contours.get(bi),rect=cv.boundingRect(cnt),asp=rect.height/Math.max(rect.width,1);
    var hull=T(new cv.Mat());cv.convexHull(cnt,hull,false,true);
    var sol=ba/Math.max(cv.contourArea(hull),1);
    var F=LOCATE.flame,present=(sol<F.maxSolidity&&asp>F.minAspect&&asp<F.maxAspect);
    return{present:present,sol:sol,asp:asp,component:{x:rect.x,y:rect.y,width:rect.width,height:rect.height},reason:present?'flame-shape':'not-flame-shape'};
  }catch(e){console.warn('flameShapeGate error',e);return{present:true,reason:'error-skip'};}
  finally{for(var m=0;m<mats.length;m++){try{mats[m].delete();}catch(e){}}}
}

function detectPatternROI(src){
  var mats=[];function T(m){mats.push(m);return m;}
  try{
    var w=src.cols,h=src.rows,minSide=Math.min(w,h);
    var bgr=T(new cv.Mat());cv.cvtColor(src,bgr,cv.COLOR_RGBA2BGR);
    var lab=T(new cv.Mat());cv.cvtColor(bgr,lab,cv.COLOR_BGR2Lab);
    var d=lab.data,x0=Math.floor(w*.18),x1=Math.ceil(w*.82);
    var y0=Math.floor(h*.05),y1=Math.ceil(h*.68),chromas=[];
    var x,y,i,a,b,c,row;
    for(y=y0;y<y1;y++){row=y*w;for(x=x0;x<x1;x++){
      i=(row+x)*3;a=d[i+1]-128;b=d[i+2]-128;
      if(b>2&&a>-35)chromas.push(Math.sqrt(a*a+b*b));
    }}
    if(chromas.length<500)return null;
    chromas.sort(function(p,q){return p-q;});
    var threshold=Math.max(16,chromas[Math.floor(chromas.length*.88)]);
    var mask=T(cv.Mat.zeros(h,w,cv.CV_8UC1)),md=mask.data;
    for(y=y0;y<y1;y++){row=y*w;for(x=x0;x<x1;x++){
      i=(row+x)*3;a=d[i+1]-128;b=d[i+2]-128;c=Math.sqrt(a*a+b*b);
      if(c>threshold&&b>2&&a>-35)md[row+x]=255;
    }}
    var k3=T(cv.Mat.ones(3,3,cv.CV_8U)),k5=T(cv.Mat.ones(5,5,cv.CV_8U));
    cv.morphologyEx(mask,mask,cv.MORPH_OPEN,k3);
    cv.morphologyEx(mask,mask,cv.MORPH_CLOSE,k5);
    var labels=T(new cv.Mat()),stats=T(new cv.Mat()),cents=T(new cv.Mat());
    var count=cv.connectedComponentsWithStats(mask,labels,stats,cents,8,cv.CV_32S);
    var components=[];
    for(var comp=1;comp<count;comp++){
      var area=stats.intAt(comp,4),left=stats.intAt(comp,0),top=stats.intAt(comp,1);
      var cw=stats.intAt(comp,2),ch=stats.intAt(comp,3);
      if(area<Math.max(180,.0012*w*h))continue;
      components.push({area:area,x:left,y:top,w:cw,h:ch,
        cx:cents.doubleAt(comp,0),cy:cents.doubleAt(comp,1)});
    }
    var flame=null,flameScore=-1,j,q,score;
    for(j=0;j<components.length;j++){
      q=components[j];
      var nx=q.cx/w,ny=q.cy/h,wr=q.w/w,hr=q.h/h;
      var aspect=q.h/Math.max(q.w,1);
      if(nx<.34||nx>.66||ny<.12||ny>.43||wr<.055||wr>.23||
         hr<.065||hr>.25||aspect<.72||aspect>1.75)continue;
      var centerPrior=Math.exp(-.5*(Math.pow((nx-.50)/.16,2)+Math.pow((ny-.26)/.18,2)));
      score=q.area*(.55+.45*centerPrior);
      if(score>flameScore){flame=q;flameScore=score;}
    }
    if(!flame)return null;

    var drop=null,dropScore=-1;
    for(j=0;j<components.length;j++){
      q=components[j];if(q===flame)continue;
      var dy=q.cy-flame.cy,dx=Math.abs(q.cx-flame.cx);
      if(dy<.65*flame.h||dy>2.25*flame.h||dx>.75*flame.w||
         q.area<.10*flame.area||q.area>.95*flame.area)continue;
      score=q.area/(1+dx/Math.max(flame.w,1));
      if(score>dropScore){drop=q;dropScore=score;}
    }

    var r,cx,cy;
    if(drop){
      r=(drop.cy-flame.cy)/.70;
      cx=.55*flame.cx+.45*drop.cx;
    }else{
      r=1.95*Math.sqrt(flame.w*flame.h);
      cx=flame.cx;
    }
    if(!drop&&Math.max(w,h)/minSide<1.35&&r>.30*minSide)return null;
    r=Math.max(.16*minSide,Math.min(.29*minSide,r));
    cy=flame.cy+.22*r;
    if(cx-r<0||cx+r>w||cy-r<0||cy+r>h)return null;
    return{cx:Math.round(cx),cy:Math.round(cy),r:Math.round(r),
      threshold:threshold,hasDrop:!!drop,flameArea:flame.area,
      dropArea:drop?drop.area:0,score:flameScore/Math.max(w*h,1)};
  }catch(error){console.warn('detectPatternROI error',error);return null;}
  finally{for(var m=0;m<mats.length;m++){try{mats[m].delete();}catch(e){}}}
}

function scoreCircle(gray,lab,w,h,cx,cy,r){
  var nx=cx/w,ny=cy/h,nr=r/Math.min(h,w);
  var sum=0,cnt=0,warm=0,minWarmY=1e9,maxWarmY=-1;
  forDisc(w,h,cx,cy,Math.round(r*0.5),function(px,py){
    sum+=gray.ucharAt(py,px);cnt++;
    if(isWarm(lab,px,py)){warm++;if(py<minWarmY)minWarmY=py;if(py>maxWarmY)maxWarmY=py;}
  });
  var brightness=cnt>0?sum/cnt:0;
  var coverage=cnt>0?warm/cnt:0;
  var span=maxWarmY>=minWarmY?(maxWarmY-minWarmY)/Math.max(r,1):0;
  var upper=0,lower=0,pairWarm=0,samples=0;
  forDisc(w,h,cx,cy,Math.round(r*.90),function(px,py,dx,dy){
    samples++;
    if(isWarm(lab,px,py)){pairWarm++;if(dy<-.08*r)upper++;else if(dy>.08*r)lower++;}
  });
  var balance=Math.min(upper,lower)/Math.max(pairWarm,1);
  var pairCoverage=pairWarm/Math.max(samples,1);
  var centerDx=(nx-.50)/.30,centerDy=(ny-.43)/.30;
  var centerPrior=Math.exp(-.5*(centerDx*centerDx+centerDy*centerDy));
  var radiusPrior=Math.exp(-.5*Math.pow((nr-.30)/.14,2));
  var apertureDx=(nx-.50)/.18,apertureDy=(ny-.48)/.22;
  var apertureCenterPrior=Math.exp(-.5*(apertureDx*apertureDx+apertureDy*apertureDy));
  var score=(coverage+0.05*Math.min(span,1.8))*Math.sqrt(nr)+
    .08*centerPrior+.10*radiusPrior+.35*balance+.08*apertureCenterPrior;
  return{score:score,brightness:brightness,balance:balance,pairCoverage:pairCoverage};
}

function houghAperture(src,context){
  var h=src.rows,w=src.cols,side=Math.min(h,w),H=LOCATE.hough;
  var gray=new cv.Mat();
  cv.cvtColor(src,gray,cv.COLOR_RGBA2GRAY);
  var blurred=new cv.Mat();
  cv.GaussianBlur(gray,blurred,new cv.Size(H.blur,H.blur),H.sigma);
  var circles=new cv.Mat();
  cv.HoughCircles(blurred,circles,cv.HOUGH_GRADIENT,H.dp,Math.round(side*H.minDistance),H.canny,H.votes,
    Math.round(side*H.minRadius),Math.round(side*H.maxRadius));
  blurred.delete();
  if(circles.cols===0){
    gray.delete();circles.delete();
    return{reject:'No circular window found'};
  }
  var bgr=new cv.Mat();
  cv.cvtColor(src,bgr,cv.COLOR_RGBA2BGR);
  var labMat=new cv.Mat();
  cv.cvtColor(bgr,labMat,cv.COLOR_BGR2Lab);
  bgr.delete();
  var lab={data:labMat.data,cols:labMat.cols};
  try{
    var tight=Math.max(w,h)/Math.max(side,1)<LOCATE.tightCropRatio;
    var box=tight?LOCATE.central.tight:LOCATE.central.wide,radius=LOCATE.central.radius;
    var best={cx:0,cy:0,r:0,brightness:-1,score:-1,source:'auto'};
    var valid=0,outer=null,outerDistance=1e9,compact=null,wideOuter=null,P=LOCATE.pair;
    for(var i=0;i<circles.cols;i++){
      var cx=Math.round(circles.data32F[i*3]);
      var cy=Math.round(circles.data32F[i*3+1]);
      var r=Math.round(circles.data32F[i*3+2]);
      var nx=cx/w,ny=cy/h,nr=r/side;
      if(!(nx>=box.x[0]&&nx<=box.x[1]&&ny>=box.y[0]&&ny<=box.y[1]&&nr>=radius[0]&&nr<=radius[1]))continue;
      valid++;
      if(tight&&nr>=LOCATE.flangeRadius){
        var outerDx=nx-.50,outerDy=ny-.52;
        var outerD=Math.sqrt(outerDx*outerDx+outerDy*outerDy);
        if(outerD<outerDistance){outerDistance=outerD;outer={cx:cx,cy:cy,r:r};}
      }
      var s=scoreCircle(gray,lab,w,h,cx,cy,r);
      if(s.score>best.score)best={cx:cx,cy:cy,r:r,brightness:s.brightness,score:s.score,source:'auto'};
      var paired=s.balance>=P.minBalance&&s.pairCoverage>=P.minCoverage;
      if(nr<=LOCATE.compact.maxRadius&&ny<=(tight?LOCATE.compact.maxY.tight:LOCATE.compact.maxY.wide)&&paired){
        var compactRadiusPrior=Math.exp(-.5*Math.pow((nr-.17)/.05,2));
        var compactScore=s.score+.65*s.pairCoverage+.20*s.balance+.35*compactRadiusPrior;
        if(!compact||compactScore>compact.score)
          compact={cx:cx,cy:cy,r:r,score:compactScore,brightness:s.brightness};
      }
      if(!tight&&nr>LOCATE.wideOuter.radius[0]&&nr<=LOCATE.wideOuter.radius[1]&&ny<=LOCATE.wideOuter.maxY&&paired){
        var wideOuterScore=s.score+.45*s.pairCoverage+.15*s.balance;
        if(!wideOuter||wideOuterScore>wideOuter.score)
          wideOuter={cx:cx,cy:cy,r:r,score:wideOuterScore,brightness:s.brightness};
      }
    }
    if(valid===0)return{reject:'No central chamber circle found — align/retake'};
    if(compact){
      best={cx:compact.cx,cy:compact.cy,r:compact.r,brightness:compact.brightness,source:'compact-aperture'};
    }else if(wideOuter){
      best={cx:wideOuter.cx,cy:wideOuter.cy,r:Math.round(wideOuter.r*LOCATE.wideOuter.apertureFraction),
        brightness:wideOuter.brightness,source:'wide-outer-derived-aperture'};
    }else if(tight&&outer){
      var L=LOCATE.tightLayout,k=L.weight;
      var tcx=Math.round(k*(w*L.cx)+(1-k)*outer.cx);
      var tcy=Math.round(k*(h*L.cy)+(1-k)*outer.cy);
      var tr=Math.round(k*(side*L.radius)+(1-k)*(outer.r*L.flangeFraction));
      var brSum=0,brCount=0;
      forDisc(w,h,tcx,tcy,Math.max(2,Math.round(tr*.45)),function(px,py){brSum+=gray.ucharAt(py,px);brCount++;});
      best={cx:tcx,cy:tcy,r:tr,brightness:brCount?brSum/brCount:best.brightness,source:'tight-crop-aperture'};
    }else if(context.calibrated&&context.circleRegistration&&!registrationCompatible(context.circleRegistration,w,h)){
      best.source='auto-reframed';
    }
    if(best.brightness<LOCATE.minBrightness)return{reject:'Circle too dark'};
    return best;
  }finally{
    circles.delete();gray.delete();labMat.delete();
  }
}

function registrationCompatible(registration,w,h){
  var currentAspect=w/Math.max(h,1);
  var registeredAspect=registration&&isFinite(registration.aspect)?registration.aspect:currentAspect;
  return Math.abs(Math.log(currentAspect/Math.max(registeredAspect,1e-9)))<=LOCATE.registrationAspectTolerance;
}

function chooseCircle(src,context){
  var h=src.rows,w=src.cols,side=Math.min(h,w);
  var manual=context.manualROI,registration=context.circleRegistration;
  if(manual)return{cx:Math.round(manual.cx*w),cy:Math.round(manual.cy*h),r:Math.round(manual.rPct/100*side),source:'manual'};
  var pattern=detectPatternROI(src);
  if(pattern)return{cx:pattern.cx,cy:pattern.cy,r:pattern.r,source:pattern.hasDrop?'pattern-pair':'pattern-flame'};
  if(context.calibrated&&registration&&registrationCompatible(registration,w,h)){
    return{cx:Math.round(registration.cx*w),cy:Math.round(registration.cy*h),r:Math.round(registration.r*side),
      source:'calibration-lock'};
  }
  return houghAperture(src,context);
}

function serverConfirmsFlame(evidence){
  var F=LOCATE.flame;
  return evidence.quarter_turns===0&&evidence.flame_area>0&&evidence.droplet_area>0&&
    evidence.flame_solidity<F.maxSolidity&&evidence.flame_aspect>F.minAspect&&evidence.flame_aspect<F.maxAspect&&
    evidence.ink_fraction>0&&evidence.ink_fraction<=.35&&evidence.separation>.05;
}

function locateSensor(src,context){
  var h=src.rows,w=src.cols;
  var circle=chooseCircle(src,context);
  if(circle.reject)return noSensor(circle.reject);
  var bCx=circle.cx,bCy=circle.cy,bR=circle.r;

  var innerR=Math.round(bR*0.90),innerR2=innerR*innerR,nPx=0;
  for(var yy=Math.max(0,bCy-innerR);yy<Math.min(h,bCy+innerR);yy++){
    for(var xx=Math.max(0,bCx-innerR);xx<Math.min(w,bCx+innerR);xx++){
      if((xx-bCx)*(xx-bCx)+(yy-bCy)*(yy-bCy)<=innerR2)nPx++;
    }
  }
  if(nPx<LOCATE.minPixels)return noSensor('Too few pixels ('+nPx+')');

  var flame=flameShapeGate(src,bCx,bCy,bR);
  var evidence=context.presenceEvidence;
  if(flame&&flame.present===false&&evidence&&context.manualROI&&serverConfirmsFlame(evidence)){
    flame={present:true,reason:'isolated-flame-and-droplet',sol:evidence.flame_solidity,asp:evidence.flame_aspect};
  }
  if(flame&&flame.present===false){
    return noSensor('No sample detected — flame indicator not found ('+flame.reason+
        (flame.sol!=null?' sol='+flame.sol.toFixed(2)+' asp='+flame.asp.toFixed(2):'')+')',
      {_presence:flame,_dbgGeo:{cx:bCx,cy:bCy,r:bR,w:w,h:h}});
  }

  return{state:'undecided',
    _raw:{_circleRegistration:{cx:bCx/w,cy:bCy/h,r:bR/Math.min(h,w),aspect:w/Math.max(h,1)}},
    dbg:'['+circle.source+']'+(context.calibrated?' [CAL]':''),
    _dbgGeo:{cx:bCx,cy:bCy,r:bR,innerR:innerR,w:w,h:h,roiSource:circle.source}};
}
