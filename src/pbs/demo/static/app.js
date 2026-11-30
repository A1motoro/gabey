'use strict';
const $=id=>document.getElementById(id), names={left:'Left',right:'Right'};
let config,data,time=0,playing=false,previous=null,busy=false,summaryShown=false;
const controls={gap_d:['Initial gap','m',1],rel_v:['Relative speed · ego − agent','m/s',.5],cut_in_t:['Cut-in starts','s',.1],lc_T:['Lane-change duration','s',.1]};
const mix=(a,b,f)=>a+(b-a)*f,fmt=(v,d=1)=>v==null?'—':v.toFixed(d);
const optionKeys = ['scene_id','left_system','right_system','policy','vehicle_width','noise_level'];
const endTime = () => data.fixed.duration;
const isBrake = action => ['brake','hard_brake','soft_brake'].includes(action);
function selection() {
 const settings = Object.fromEntries(optionKeys.map(k => [k, $(k).value]));
 settings.vehicle_width = Number(settings.vehicle_width);
 if (settings.scene_id === 'synthetic') {
   for (const k of Object.keys(controls)) settings[k] = Number($(k).value);
 }
 return settings;
}
function updateSceneControls(){
 $('synthetic-settings').hidden = $('scene_id').value !== 'synthetic';
 $('scene-info').textContent = $('synthetic-settings').hidden
   ? 'Recorded traffic follows the selected clip. Both systems control their own ego vehicle.'
   : 'Both systems receive the same cut-in trajectory.';
}
function updateField(k){
 $(k+'-value').textContent=`${Number($(k).value).toFixed(1)} ${controls[k][1]}`;
 const relative=Number($('rel_v').value),gap=Number($('gap_d').value),ego=config.fixed.v_ego;
 const catchUp=relative>0?`${fmt(gap/relative,2)} s to catch up without braking`:'no catch-up at constant speeds';
 $('scenario-explanation').textContent=`Inputs: ego ${fmt(ego)} m/s · agent longitudinal speed ${fmt(ego-relative)} m/s · ${catchUp}.`;
}
function setParams(p){for(const k of Object.keys(controls)){$(k).value=p[k];updateField(k);}}
function pause(){playing=false;$('play').textContent='Play';}
function play(){if(!data||busy)return;if(time>=endTime()){time=0;window.demoPresentation?.onReplay();}playing=true;$('play').textContent='Pause';window.demoPresentation?.onPlay(time);}
async function run(){
 pause();busy=true;$('error').hidden=true;window.demoPresentation?.setLoading(true);
 for(const el of $('parameters').elements)el.disabled=true;
 for(const id of ['run','play','replay','step','timeline'])$(id).disabled=true;
 $('run').textContent='Simulating…';
 try{
  const response=await fetch('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(selection())});
  const result=await response.json();if(!response.ok)throw new Error(result.error);
  const [left, right] = result.comparison;
  data = {...result, systems:{left:result.systems[left], right:result.systems[right]}};
  time=0;summaryShown=false;$('dirty').hidden=true;
  $('summary').textContent='Play to the end to compare braking onset and clearance.';
  $('timeline').max=endTime();
  const synthetic=data.source.kind==='synthetic';
  const chosen=config.presets[$('preset').value];
  $('scene-name').textContent=synthetic
    ? (Object.keys(controls).every(k=>Number($(k).value)===chosen.params[k])?chosen.label:'Custom cut-in')
    : 'Waymo · '+data.source.label;
  $('source-note').textContent=synthetic?'Synthetic cut-in · agent trajectory replay':
    'Waymo '+data.source.record_id+' · '+data.source.road_kind+' · '+data.source.ego_path_mode;
  const fixed=data.fixed;
  $('run-settings').textContent=[
    fixed.policy==='staged'?'L3 staged braking':'L2 hysteresis',
    fixed.vehicle_width_m.toFixed(1)+' m width', fixed.noise_level==='none'?'no noise':fixed.noise_level+' noise',
    ...(fixed.duration < fixed.scene_duration ? ['Oracle comparison shortened to preserve recorded future'] : [])
  ].join(' · ');
  $('policy-note').textContent=fixed.policy==='staged'
    ? `Soft brake < ${fixed.t_on_soft.toFixed(1)} s · release > ${fixed.t_off_soft.toFixed(1)} s. Hard brake < ${fixed.t_on_hard.toFixed(1)} s · release > ${fixed.t_off_hard.toFixed(1)} s. Jerk limits: comfort ${fixed.jerk_soft}, emergency ${fixed.jerk_hard} m/s³.`
    : 'Brake below 2.0 s · release above 3.0 s · braking magnitude 6 m/s².';
  for(const n of ['left','right']){
    const side=data.systems[n];
    names[n]=side.label;$(n+'-title').textContent=side.label;$(n+'-legend').textContent=side.label;
    $(n+'-road').setAttribute('aria-label',side.label+' road replay');
    side.frames=Array.from({length:data.t.length},()=>[]);
    for(const frame of side.trace)side.frames[Math.round(frame.t/data.fixed.dt)].push(frame);
  }
  data.hasStd=Object.values(data.systems).some(s=>s.trace.some(f=>f.predicted_std));
  data.hasBoxes=Object.values(data.systems).some(s=>s.trace.some(f=>f.forecast_boxes?.length));
  window.demoPresentation?.onData(data);
 }catch(error){$('error').textContent=error.message+' Adjust parameters or retry.';$('error').hidden=false;}
 finally{for(const el of $('parameters').elements)el.disabled=false;busy=false;$('run').textContent='Run simulation';$('run').disabled=false;for(const id of ['play','replay','step','timeline'])$(id).disabled=!data;window.demoPresentation?.setLoading(false);render();}
}
function sample(ts,vs,t){let lo=0,hi=ts.length-1;while(lo+1<hi){const m=(lo+hi)>>1;if(ts[m]<=t)lo=m;else hi=m;}return mix(vs[lo],vs[hi],Math.max(0,Math.min(1,(t-ts[lo])/(ts[hi]-ts[lo]||1))));}
function canvasContext(canvas){const r=canvas.getBoundingClientRect(),dpr=devicePixelRatio||1;if(canvas.width!==Math.round(r.width*dpr)||canvas.height!==Math.round(r.height*dpr)){canvas.width=Math.round(r.width*dpr);canvas.height=Math.round(r.height*dpr);}const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,r.width,r.height);return[ctx,r.width,r.height];}
function rounded(c,x,y,w,h,r,fill){c.fillStyle=fill;c.beginPath();c.roundRect(x,y,w,h,r);c.fill();}
function car(c,x,y,angle,scale,color,brake,label,options={}){
 c.save();c.translate(x,y);c.rotate(-angle);const l=data.fixed.vehicle_length_m*scale,w=data.fixed.vehicle_width_m*scale;
 c.shadowColor='#17252150';c.shadowBlur=7;c.shadowOffsetX=3;c.shadowOffsetY=5;
 rounded(c,-l/2,-w/2,l,w,4,color==='blue'?'#175581':'#9e501f');c.shadowColor='transparent';
 rounded(c,-l/2,-w/2,l,w-1,4,color==='blue'?'#318ac5':'#e69b4a');
 rounded(c,-l*.22,-w*.38,l*.47,w*.72,3,color==='blue'?'#80bdd8':'#f1c184');
 rounded(c,l*.14,-w*.33,l*.11,w*.62,2,'#244a53');rounded(c,-l*.22,-w*.31,l*.09,w*.58,2,'#35515a');
 c.fillStyle=brake?'#ff302c':'#9a3430';c.fillRect(-l/2-1,-w*.37,3,w*.24);c.fillRect(-l/2-1,w*.15,3,w*.24);
 c.fillStyle='#fff5cd';c.fillRect(l/2-2,-w*.37,2,w*.22);c.fillRect(l/2-2,w*.15,2,w*.22);c.restore();
 const font=options.fontSize??10,boxWidth=options.width??44,boxHeight=font+6,labelY=options.above?y-w/2-boxHeight-6:y+w/2+6;rounded(c,x-boxWidth/2,labelY,boxWidth,boxHeight,3,'#eff3e9');c.fillStyle='#243a35';c.textAlign='center';c.font=`600 ${font}px sans-serif`;c.fillText(label,x,labelY+font+2);
}
function drawRoad(name, k, f, panelTime) {
 const [c,w,h]=canvasContext($(name+'-road'));
 const side=data.systems[name], lane=data.lane_width, other=data.systems[name==='left'?'right':'left'];
 const position=(times,track,t)=>[sample(times,track.x,t),sample(times,track.y,t)];
 const ego=position(data.t,side,panelTime);
 const cars=data.agents.map(a=>position(a.t,a,panelTime));
 const both=other.first_collision_t==null || panelTime<=other.first_collision_t;
 const otherEgo=both?position(data.t,other,panelTime):ego;
 const cx=(ego[0]+otherEgo[0])/2, points=[ego,otherEgo,...cars];
 if($('prediction').checked && data.hasBoxes){
   for(const panel of Object.values(data.systems)){
     for(const frame of panel.frames[k]||[]){
       for(const box of frame.forecast_boxes||[]){
         const [x,y]=frame.predicted[box.step-1];
         const radius=Math.hypot(box.length,box.width)/2;
         points.push([x-radius,y-radius],[x+radius,y+radius]);
       }
     }
   }
 }
 const xs=points.map(p=>p[0]-cx), ys=points.map(p=>p[1]);
 const ymin=Math.min(...ys), ymax=Math.max(...ys);
 const scale=Math.min(w/28, (h-65)/(ymax-ymin+9),
   w*.32/(5-Math.min(0,...xs)), w*.68/(5+Math.max(0,...xs)));
 const cy=(ymin+ymax)/2, xy=(x,y)=>[w*.32+(x-cx)*scale,h*.55-(y-cy)*scale];
 function line(poly, color, width, dash=[]){
   c.beginPath();poly.forEach(([x,y],i)=>i?c.lineTo(...xy(x,y)):c.moveTo(...xy(x,y)));
   c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([]);
 }
 const mapped=data.source.road_kind==='recorded road markings';
 c.fillStyle=mapped?'#434f4d':'#dce3d7';c.fillRect(0,0,w,h);
 if(mapped){
   for(const poly of data.road_lines)line(poly,'#d5d9ca',1.2);
   line(data.ego_path,'#8ac4bb',1.4,[3,5]);
 }else{
   const lines=data.road_lines?.length ? data.road_lines :
     [-lane/2,lane/2,lane*1.5].map(y=>[[cx-1000,y],[cx+1000,y]]);
   const offsets=lines.map(poly=>poly[0][1]);
   const upper=xy(0,Math.max(...offsets))[1], lower=xy(0,Math.min(...offsets))[1];
   c.fillStyle='#434f4d';c.fillRect(0,upper,w,lower-upper);
   lines.forEach((poly,i)=>line(poly,'#e3e5d6',1.6,i>0 && i<lines.length-1?[12,12]:[]));
 }
 const frames=side.frames[k]||[];
 if($('prediction').checked){
   for(const frame of frames){
     if(!frame.predicted.length)continue;
     const origin=[frame.observed.x.at(-1),frame.observed.y.at(-1)];
     if(frame.predicted_std){
       frame.predicted.forEach((point,i)=>{
         if(i%5!==4 && i!==frame.predicted.length-1)return;
         const [lon,lat]=frame.predicted_std[i];
         const angle=-frame.observed.heading_last;
         c.beginPath();c.ellipse(...xy(...point),lon*scale,lat*scale,angle,0,Math.PI*2);
         c.fillStyle='rgba(249,190,110,.27)';c.fill();
       });
     }
     line([origin,...frame.predicted],'#ffd18a',2,[5,5]);
     for(const box of frame.forecast_boxes||[]){
       const [x,y]=xy(...frame.predicted[box.step-1]);
       const length=box.length*scale, width=box.width*scale;
       c.save();c.translate(x,y);c.rotate(-box.heading);
       c.setLineDash([4,3]);
       c.strokeStyle='#75421d';c.lineWidth=2.5;
       c.strokeRect(-length/2,-width/2,length,width);
       c.strokeStyle='#ffd099';c.lineWidth=1;
       c.strokeRect(-length/2,-width/2,length,width);c.restore();
     }
   }
 }
 const hit=side.first_collision_t!=null && panelTime>=side.first_collision_t;
 const nearest=frames.filter(frame=>frame.considered && frame.ttc!=null).sort((a,b)=>a.ttc-b.ttc)[0];
 if(window.demoPresentation){
   const target=nearest?data.agents.findIndex(a=>a.agent_id===nearest.agent_id):
     cars.reduce((best,p,i)=>best<0 || Math.hypot(p[0]-ego[0],p[1]-ego[1])<
       Math.hypot(cars[best][0]-ego[0],cars[best][1]-ego[1])?i:best,-1);
   if(target>=0)line([ego,cars[target]],'#cfe3df',1,[4,5]);
   const label=hit?'Contact · panel frozen':nearest?'Assessed TTC '+fmt(nearest.ttc,2)+' s':
     frames.length && frames.every(frame=>!frame.considered)?'Outside ego lane':'No assessed conflict';
   c.font='600 12px sans-serif';const tw=c.measureText(label).width+16;
   rounded(c,10,8,tw,23,4,hit?'#ffede6':'#edf2e8');c.fillStyle='#243a35';c.textAlign='left';c.fillText(label,18,24);
 }
 for(const [i,a] of data.agents.entries()){
   car(c,...xy(...cars[i]),sample(a.t,a.heading,panelTime),scale,'orange',false,
       cars.length===1?'AGENT':String(i+1),{width:cars.length===1?44:22,above:true});
 }
 const next=Math.min(k+1,side.heading.length-1), angle=side.heading[k];
 const turn=side.heading[next]-angle;
 car(c,...xy(...ego),angle+f*Math.atan2(Math.sin(turn),Math.cos(turn)),scale,'blue',
     !hit && k<side.executed_steps && isBrake(side.action[k]),'EGO');
 const bar=5*scale;
 c.fillStyle=mapped?'#f0f3e8':'#233e34';c.fillRect(w-bar-12,h-10,bar,2);
 c.font='10px sans-serif';c.textAlign='right';c.fillText('5 m',w-12,h-14);
}

function drawChart(k){
 const maxSpeed = Math.max(5,5*Math.ceil(data.fixed.v_ego/5));
 const[c,w,h]=canvasContext($('chart')),left=35,right=w-10,top=13,bottom=h-23,x=t=>left+t/endTime()*(right-left),y=v=>bottom-v/maxSpeed*(bottom-top);
 c.font='10px sans-serif';c.lineWidth=1;
 for(const v of[0,maxSpeed/3,2*maxSpeed/3,maxSpeed]){c.strokeStyle='#d0d7cd';c.beginPath();c.moveTo(left,y(v));c.lineTo(right,y(v));c.stroke();c.fillStyle='#526360';c.textAlign='right';c.fillText(Number(v.toFixed(1)),left-8,y(v)+3);}
 for(const t of[0,endTime()/4,endTime()/2,3*endTime()/4,endTime()]){c.fillStyle='#526360';c.textAlign='center';c.fillText(t+' s',x(t),h-5);}c.textAlign='left';c.fillText('m/s',0,10);
 for(const n of['left','right']){c.strokeStyle=n==='right'?'#176c59':'#80669b';c.lineWidth=2;c.setLineDash(n==='left'?[5,3]:[]);c.beginPath();const s=data.systems[n],until=Math.min(time,s.first_collision_t??endTime());for(let i=0;i<=k&&data.t[i]<=until;i++){const p=[x(data.t[i]),y(s.v[i])];if(i)c.lineTo(...p);else c.moveTo(...p);}c.lineTo(x(until),y(sample(data.t,s.v,until)));c.stroke();const onset=s.summary.brake_onset_t;if(onset!=null&&onset<=until+1e-8){c.setLineDash([2,3]);c.lineWidth=1;c.beginPath();c.moveTo(x(onset),top);c.lineTo(x(onset),bottom);c.stroke();}}
 c.setLineDash([]);c.strokeStyle='#9c5b27';c.lineWidth=1;c.beginPath();c.moveTo(x(time),top);c.lineTo(x(time),bottom);c.stroke();
}
function render(){
 if(!data)return;
 $('sigma-legend').hidden=!$('prediction').checked || !data.hasStd;
 $('ua-legend').hidden=!$('prediction').checked || !data.hasBoxes;
 const k=Math.min(Math.floor(time/data.fixed.dt+1e-8),data.t.length-1);
 for(const n of['left','right']){
   const s=data.systems[n],panelTime=Math.min(time,s.first_collision_t??endTime()),hit=s.first_collision_t!=null&&time>=s.first_collision_t;
   const position=Math.min(panelTime/data.fixed.dt,data.t.length-1),j=Math.min(Math.floor(position+1e-8),data.t.length-1),f=Math.max(0,position-j);
   const finished=j>=s.executed_steps,brake=!hit&&!finished&&isBrake(s.action[j]),b=$(n+'-action');
   b.textContent=hit?'COLLISION · FROZEN':finished?'FINISHED':s.action[j].replace('_',' ').toUpperCase();
   b.className='action'+(brake||hit?' brake':'')+(finished&&!hit?' finished':'')+' '+(!hit&&!finished?s.action[j]:'');
   const onset=s.summary.brake_onset_t;
   $(n+'-status').textContent=`First brake: ${onset!=null&&onset<=panelTime+1e-8?fmt(onset,2)+' s':'—'} · panel t = ${fmt(panelTime,2)} s`;
   const count=hit?s.summary.brake_count:s.braking.count[j],duration=hit?s.summary.brake_duration_s:s.braking.duration_s[j];
   $(n+'-metrics').innerHTML=`<div><small>Ego speed</small><strong>${fmt(sample(data.t,s.v,panelTime))}</strong><em>m/s</em></div><div><small>Estimated TTC</small><strong>${fmt(s.ttc[j])}</strong><em>s</em></div><div><small>Center distance</small><strong>${fmt(hit?s.summary.min_dist:s.distance[j])}</strong><em>m</em></div><div title="BRAKE command episodes / cumulative commanded time"><small>Brake events · time</small><strong>${count}</strong><em> / ${fmt(duration,2)} s</em></div>`;
   $(n+'-comfort').textContent='Max decel '+fmt(s.comfort.max_decel[j],2)+' m/s² · Peak jerk '+fmt(s.comfort.peak_jerk[j],2)+' m/s³';
   drawRoad(n,j,f,panelTime);
 }
 $('timeline').value=time;$('clock').textContent=`${time.toFixed(2)} / ${endTime().toFixed(1)} s`;const p=data.params;$('phase').textContent=time>=endTime()?'Run complete':data.source.kind!=='synthetic'?'Recorded traffic':time<p.cut_in_t?'Before cut-in':time<p.cut_in_t+p.lc_T?'Agent changing lanes':'Agent in ego lane';drawChart(k);
 if(time>=endTime()&&!summaryShown){
   const rows=['left','right'].map(n=>{
     const s=data.systems[n].summary;
     return `<tr><td>${names[n]}</td><td>${s.brake_onset_t==null?'Not triggered':fmt(s.brake_onset_t)+' s'}</td><td>${s.brake_count}</td><td>${fmt(s.brake_duration_s,2)} s</td><td>${fmt(s.min_dist,2)} m</td><td>${s.collision?'Yes':'No'}</td><td>${fmt(s.metrics_until_t,2)} s</td></tr>`;
   }).join('');
   const events=['left','right'].flatMap(n=>data.systems[n].braking.episodes.map(e=>`<tr><td>${names[n]}</td><td>${fmt(e.start_t,2)} s</td><td>${e.release_t==null?'Held at panel end':fmt(e.release_t,2)+' s'}</td><td>${fmt(e.duration_s,2)} s</td></tr>`)).join('');
   $('summary').innerHTML='<table><thead><tr><th>System</th><th>First brake</th><th>Events</th><th>Brake time</th><th>Min. distance</th><th>Collision</th><th>Panel end</th></tr></thead><tbody>'+rows+'</tbody></table>'+`<span class="lead">${data.lead_time_s==null?'Lead time unavailable: one or both systems did not brake.':data.lead_time_s===0?'Both systems first brake at the same time.':data.lead_time_s>0?names.right+' brakes '+fmt(data.lead_time_s,2)+' s earlier.':names.right+' brakes '+fmt(-data.lead_time_s,2)+' s later.'}</span>`+(events?'<details class="brake-log"><summary>Brake / release event log</summary><p>One event = entry into BRAKE. Each side is measured until contact or run end.</p><table><thead><tr><th>System</th><th>Start</th><th>Release</th><th>Duration</th></tr></thead><tbody>'+events+'</tbody></table></details>':'');
   summaryShown=true;
 }
 else if(time<endTime()){if(summaryShown)$('summary').textContent='Play to the end to compare braking onset and clearance.';summaryShown=false;}
 window.demoPresentation?.render({data,time,playing,busy});
}
function tick(stamp){if(playing&&previous!=null){const target=Math.min(endTime(),time+Math.min((stamp-previous)/1000,.1)*Number($('speed').value)),stop=window.demoPresentation?.advance(time,target);time=stop?.time??target;if(stop?.pause||time>=endTime())pause();render();}previous=stamp;requestAnimationFrame(tick);}
async function init(){try{
 const response=await fetch('/api/config');if(!response.ok)throw new Error('Could not load configuration.');config=await response.json();
 for(const [id,choices] of Object.entries({scene_id:config.scenes,left_system:config.systems,right_system:config.systems})){
   for(const [value,label] of Object.entries(choices)) $(id).add(new Option(label,value));
 }
 for(const key of optionKeys){
   $(key).value=String(config.ui_defaults[key]);
   $(key).addEventListener('change',()=>{$('dirty').hidden=false;updateSceneControls();});
 }
 updateSceneControls();
 $('preset').innerHTML=Object.entries(config.presets).map(([key,p])=>`<option value="${key}">${p.label}</option>`).join('');
 $('fields').innerHTML=Object.entries(controls).map(([k,[label,unit,step]])=>`<div class="field"><label for="${k}">${label}<output id="${k}-value" for="${k}"></output></label><input type="range" id="${k}" min="${config.ranges[k][0]}" max="${config.ranges[k][1]}" step="${step}"></div>`).join('');setParams(config.defaults);
 for(const k of Object.keys(controls))$(k).addEventListener('input',()=>{updateField(k);$('dirty').hidden=false;window.demoPresentation?.onParameters();});
 $('preset').addEventListener('change',()=>{setParams(config.presets[$('preset').value].params);$('dirty').hidden=false;window.demoPresentation?.onParameters();});
 $('parameters').addEventListener('submit',e=>{e.preventDefault();run();});$('play').addEventListener('click',()=>{if(playing)pause();else play();render();});
 $('replay').addEventListener('click',()=>{time=0;window.demoPresentation?.onReplay();play();render();});$('step').addEventListener('click',()=>{pause();time=Math.min(endTime(),(Math.floor(time/.1+1e-6)+1)*.1);window.demoPresentation?.onSeek(time);render();});
 $('timeline').addEventListener('input',()=>{pause();time=Number($('timeline').value);window.demoPresentation?.onSeek(time);render();});$('prediction').addEventListener('change',render);window.addEventListener('resize',render);document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});new ResizeObserver(render).observe($('left-road'));
 await run();requestAnimationFrame(tick);
 }catch(error){$('error').textContent=error.message+' Reload the page to retry.';$('error').hidden=false;$('run').disabled=true;}}
window.demoPresentation?.attach({
 state:()=>({data,time,playing,busy}),
 seek:t=>{pause();time=Math.max(0,Math.min(endTime(),t));window.demoPresentation.onSeek(time);render();},
 pause,render,
 toggle:()=>{if(playing)pause();else play();render();}
});
init();
