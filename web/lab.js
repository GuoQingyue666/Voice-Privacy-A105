const $=id=>document.getElementById(id), pct=v=>(100*v).toFixed(1)+'%';
const players=[new Audio(),new Audio()];
let input=null, current=0, result=null, study;
function statusText(t,bad=false){$('status').textContent=t;$('status').className=bad?'error':''}
function paint(i){
 const c=$('wave'+i),ctx=c.getContext('2d'),a=players[i],v=result?.waves[i];
 ctx.clearRect(0,0,c.width,c.height);
 if(!v){ctx.fillStyle='#46616a';ctx.fillRect(0,49,1000,2);return}
 v.forEach((x,j)=>{ctx.fillStyle=j/v.length<a.currentTime/a.duration?'#fff':i?'#80e8c3':'#92bce4';let h=Math.max(2,x*100);ctx.fillRect(j*1000/v.length,50-h/2,3,h)});
 $('clock'+i).textContent=a.currentTime.toFixed(1)+' / '+result.duration.toFixed(1)+' s'
}
players.forEach((a,i)=>{
 $('tracks').insertAdjacentHTML('beforeend','<div class="track"><button disabled id="play'+i+'" aria-label="播放或暂停'+(i?'保护音频':'原声')+'">▶</button><div><div class="line"><b>'+(i?'保护后的语音':'预处理原声')+'</b><small id="clock'+i+'">等待生成</small></div><canvas width="1000" height="100" id="wave'+i+'"></canvas></div></div>');
 a.ontimeupdate=()=>paint(i);a.onpause=()=>$('play'+i).textContent='▶';a.onplay=()=>$('play'+i).textContent='Ⅱ';
 $('play'+i).onclick=async()=>{if(!a.paused){a.pause();return}if(current!==i){players[current].pause();a.currentTime=players[current].ended?0:players[current].currentTime;current=i}try{await a.play()}catch{statusText('播放失败，请重新生成音频。',true)}};
 $('wave'+i).onclick=e=>{if(result&&a.duration){a.currentTime=e.offsetX/e.target.clientWidth*a.duration;players[1-i].currentTime=a.currentTime}};paint(i)
});
function reset(){
 result=null;current=0;players.forEach((a,i)=>{a.pause();a.removeAttribute('src');a.load();$('play'+i).disabled=true;$('clock'+i).textContent='等待生成';paint(i)});
 for(const id of ['snr','cos','time'])$(id).textContent='—';
 $('download').hidden=true;$('identity').textContent=input?'自选录音 · 仅评估声纹变化':'公开示例可查看 8 人库的识别结果';
 $('filename').textContent=input?input.name:'LibriSpeech · 1988 · 6.92 秒';
 $('sample').classList.toggle('active',!input);$('upload').classList.toggle('active',!!input);
 statusText('条件已更新，请生成对比。')
}
$('file').onchange=()=>{if($('file').files[0]){input=$('file').files[0];reset()}};
$('sample').onclick=()=>{input=null;$('file').value='';reset()};
$('upload').onclick=()=>$('file').click();
$('method').onchange=$('channel').onchange=reset;
$('run').onclick=async()=>{
 reset();const controls=['run','upload','sample','method','channel','file'];controls.forEach(id=>$(id).disabled=true);
 try{
 statusText('正在处理，首次加载模型需要几秒钟…');
 let f=input;if(!f){const sample=await fetch('/api/sample');if(!sample.ok)throw Error('示例读取失败');f=new File([await sample.blob()],'sample.wav')}
 if(f.size>10485760)throw Error('文件超过 10 MB');
 const form=new FormData();form.append('file',f);
 const r=await fetch('/api/protect?method='+$('method').value+'&channel='+$('channel').value,{method:'POST',body:form});
 const d=await r.json();if(!r.ok)throw Error(typeof d.detail==='string'?d.detail:'处理失败，请检查录音格式');
 result=d;players.forEach((a,i)=>{a.src=i?d.protected:d.original;$('play'+i).disabled=false;paint(i)});
 $('snr').textContent=d.snr_db.toFixed(1)+' dB';$('cos').textContent=d.cosine_similarity.toFixed(3);$('time').textContent=d.seconds.toFixed(2)+' s';
 $('download').href=d.protected;$('download').hidden=false;
 if(d.predictions)$('identity').textContent='真实编号 1988　｜　模型预测 '+d.predictions.join(' → ');
 statusText('已生成，可切换试听。')
 }catch(e){statusText(e.message,true)}finally{controls.forEach(id=>$(id).disabled=false)}
};
function bar(target,label,v,alt=false){
 const row=document.createElement('div');row.className='bar'+(alt?' alt':'');row.innerHTML='<span></span><i><em></em></i><strong></strong>';row.firstChild.textContent=label;row.querySelector('em').style.width=pct(v);row.lastChild.textContent=pct(v);$(target).append(row)
}
function row(id,values){const tr=document.createElement('tr');for(const v of values){const td=document.createElement('td');td.textContent=v;tr.append(td)}$(id).append(tr)}
function render(){
 let more=$('set').value==='extra',e=study.extra;
 const v=more?[e.default.original,e.default.telephone,e.augmented.original,e.augmented.telephone].map(x=>x.fooling_rate_on_clean_correct):[study.main[0],study.telephone[0],study.main[3],study.telephone[1]];
 $('robust').replaceChildren();v.forEach((x,i)=>bar('robust',['默认 · 原始','默认 · 窄带','增强 · 原始','增强 · 窄带'][i],x,i%2));
 $('scope').textContent=more?'同一批 8 位说话人的 120 段新录音，未用于选模。':'增强方案在观察原测失效后设计，此处为探索性结果。'
}
fetch('/api/study').then(r=>r.json()).then(d=>{
 study=d;d.main.forEach((v,i)=>bar('bars',['Exp-TV','L2 对照','随机噪声','重采样增强'][i],v,i===3));
 d.quality.forEach((x,i)=>row('quality',[['原声','Exp-TV','L2 对照','重采样增强'][i],pct(x.wer),x.mean_stoi.toFixed(3)]));
 const sets=[d.extra.default,d.extra.augmented];sets.forEach((x,i)=>row('energy',[i?'增强':'默认',pct(x.high_band),pct(x.energy_retained)]));
 const groups=sets.flatMap(x=>[x.original,x.telephone]);
 for(const id of [...new Set(groups[0].records.map(x=>x.speaker))]){
 row('people',[id,...groups.map(g=>{const rs=g.records.filter(r=>r.speaker===id&&r.clean_prediction===id);return rs.filter(r=>r.protected_prediction!==id).length+'/'+rs.length})])}
 $('set').onchange=render;render()
}).catch(()=>$('bars').textContent='无法读取实验记录，请检查服务版本。')
