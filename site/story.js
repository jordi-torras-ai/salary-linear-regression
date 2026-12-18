'use strict';
const $=id=>document.getElementById(id);
const text=(id,txt)=>$(id).textContent=txt;
const html=(id,txt)=>$(id).innerHTML=txt;
const metric=(value,name,caption='')=>`<div><strong>${value}</strong><span>${name}</span>${caption?`<small>${caption}</small>`:''}</div>`;
const action=(id,fn)=>$(id).addEventListener('click',fn);
const nav=document.querySelector('nav'),links=[...nav.querySelectorAll('a')];
function handleScroll(){
  const target=links.filter(a=>$(a.hash.slice(1)).getBoundingClientRect().top<=112).pop();
  links.forEach(a=>a.classList.toggle('active',a===target));
  $('progress').style.width=100*scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight)+'%';
}
addEventListener('scroll',handleScroll,{passive:true});addEventListener('resize',handleScroll);
function menu(on){nav.classList.toggle('open',on);$('menu').setAttribute('aria-expanded',on)}
action('menu',()=>menu(!nav.classList.contains('open')));
nav.addEventListener('click',()=>menu(false));
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
function save(file,content,type){
  const a=document.createElement('a'),url=URL.createObjectURL(new Blob([content],{type}));
  a.download=file;a.href=url;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),20000);
}
const zipData=id=>Uint8Array.from(atob($(id).textContent),c=>c.charCodeAt(0));
action('csv',()=>save('Salary_dataset.csv',zipData('file'),'text/csv'));

action('download',()=>save('Salary-Regression.zip',zipData('archive'),'application/zip'));
const {train,test,splits}=JSON.parse($('payload').textContent);
const money=(n,d=0)=>n.toLocaleString('en-US',{style:'currency',currency:'USD',minimumFractionDigits:d,maximumFractionDigits:d});
const signed=n=>(n<0?'−':'+')+money(Math.abs(n));
const total=(a,f)=>a.reduce((s,r)=>s+f(r),0);
const mean=(a,f)=>total(a,f)/a.length;
const predict=(line,x)=>line.intercept+line.slope*x;
function fit(points){
 const mx=mean(points,r=>r.x),my=mean(points,r=>r.y);
 const slope=total(points,r=>(r.x-mx)*(r.y-my))/total(points,r=>(r.x-mx)**2);
 return {intercept:my-slope*mx,slope};
}
function evaluate(points,line){
 const residual=r=>r.y-predict(line,r.x);
 const mse=mean(points,r=>residual(r)**2),avg=mean(points,r=>r.y);
 return {rmse:Math.sqrt(mse),mae:mean(points,r=>Math.abs(residual(r))),r2:1-mse/mean(points,r=>(r.y-avg)**2)};
}
const model=fit(train),stats=evaluate(test,model);
const lower=+Math.min(...train.map(r=>r.x)).toFixed(10),upper=+Math.max(...train.map(r=>r.x)).toFixed(10);
const budget=predict(model,8.5);
const errors=test.map(r=>({...r,p:predict(model,r.x),e:r.y-predict(model,r.x)}));
html('overview',metric(train.length+test.length,'Salary records')+metric(train.length,'Used for training')+metric(test.length,'Held out for testing')+metric(`${lower}–${upper}`,'Years observed'));
html('training',train.map(r=>`<tr><td>${r.id}</td><td>${r.x.toFixed(1)}</td><td>${money(r.y)}</td></tr>`).join(''));
html('splits',splits.map(r=>`<tr><td>${r.seed}</td><td>${money(r.rmse)}</td><td>${r.r2.toFixed(3)}</td><td>${money(r.at_8_5,2)}</td></tr>`).join(''));

// Draw points, residuals and line on the same numeric scales.
function chart(line,years=null){
 const isFit=years===null, xmax=isFit?11:15;
 const ymax=isFit?Math.max(150000,Math.ceil(predict(line,xmax)/25000)*25000):175000;
 const W=630,H=414,L=71,R=606,T=29,B=351;
 const X=x=>L+(R-L)*x/xmax,Y=y=>B-(B-T)*y/ymax;
 const segment=(a,b,c,d,cls)=>`<line class="${cls}" x1="${X(a)}" y1="${Y(b)}" x2="${X(c)}" y2="${Y(d)}"/>`;
 const grid=[];
 for(let y=0;y<=ymax;y+=25000)grid.push(segment(0,y,xmax,y,'grid')+`<text x="${L-11}" y="${Y(y)+5}" text-anchor="end">${y?'$'+y/1000+'k':'$0'}</text>`);
 for(let x=0;x<=xmax;x+=isFit?1:3)grid.push(`<text x="${X(x)}" y="${B+26}" text-anchor="middle">${x}</text>`);
 const dots=train.map(r=>`<circle class="actual" cx="${X(r.x)}" cy="${Y(r.y)}" r="6.8"><title>${r.x.toFixed(1)} years · ${money(r.y)} · residual ${signed(r.y-predict(line,r.x))}</title></circle>`).join('');
 let shapes='';
 if(isFit){
   if($('gaps').checked)shapes=train.map(r=>segment(r.x,r.y,r.x,predict(line,r.x),'gap')).join('');
   shapes+=segment(0,line.intercept,xmax,predict(line,xmax),'fitted')+dots;
 }else{
   const value=predict(line,years);
   shapes=segment(0,line.intercept,lower,predict(line,lower),'outside')+segment(lower,predict(line,lower),upper,predict(line,upper),'fitted')+segment(upper,predict(line,upper),xmax,predict(line,xmax),'outside')+dots;
   shapes+=segment(0,value,years,value,'guide')+segment(years,value,years,0,'guide')+`<circle class="target" cx="${X(years)}" cy="${Y(value)}" r="9"/>`;
   const labelX=Math.min(R-50,Math.max(L+56,X(years))),labelY=Y(value)+(value>150000?39:-32);
   shapes+=`<rect class="callout" x="${labelX-52}" y="${labelY-18}" width="104" height="32" rx="4"/><text class="value" x="${labelX}" y="${labelY+4}" text-anchor="middle">${money(value)}</text>`;
 }
 const alt=isFit?`Trial salary line with intercept ${money(line.intercept)} and slope ${money(line.slope)} on 24 observed values.`:`Fitted line with a prediction of ${money(predict(line,years),2)} at ${years} years.`;
 return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${alt}">${grid.join('')}<text class="axis" x="${(L+R)/2}" y="407" text-anchor="middle">Years of experience</text>${shapes}</svg>`;
}
let fitted=false,previous=null;
function trial(){
 const line=fitted?model:{intercept:+$('intercept').value,slope:+$('slope').value};
 const err=evaluate(train,line).rmse;
 text('b0',money(line.intercept,fitted?2:0));text('b1',money(line.slope,fitted?2:0));
 text('fitError',money(err,2));text('lineLabel',fitted?'Least squares':'Your line');
 $('gapKey').hidden=!$('gaps').checked;
 text('challenge',fitted?`Minimum on these 24 records. Your previous line scored ${money(previous,2)}.`:err<6000?'Under $6,000. Try the fitted line to see the minimum.':'Try to reduce the gaps above and below the line.');
 text('trialFormula',`${fitted?'Fitted':'Trial'} salary = ${money(line.intercept,fitted?2:0)} + ${money(line.slope,fitted?2:0)} × years`);
 html('fitChart',chart(line));
}
for(const id of ['intercept','slope']){
 $(id).oninput=()=>{
   for(const k of ['intercept','slope'])$(k).value=Math.round(+$(k).value);
   fitted=false;trial()
 };
}
$('gaps').onchange=trial;
action('best',()=>{
 if(!fitted)previous=evaluate(train,{intercept:+$('intercept').value,slope:+$('slope').value}).rmse;
 fitted=true;$('intercept').value=model.intercept;$('slope').value=model.slope;trial();
});
action('resetFit',()=>{
 fitted=false;for(const k of ['intercept','slope'])$(k).value=$(k).defaultValue;
 $('gaps').checked=true;trial()
});
trial();

function evidence(){
 const tolerance=+$('limit').value;
 const n=errors.filter(r=>Math.abs(r.e)<=tolerance).length;
 text('evidence',`Role · 8.5 years of experience\nYour first estimate · ${money(+$('guess').value)}\nModel estimate · ${money(budget,2)}\nTest RMSE · ${money(stats.rmse)}   ·   ${n} of 6 predictions within ±${money(tolerance)}`);
}
function guess(){
 const first=+$('guess').value,diff=budget-first;
 text('guessValue',money(first));
 html('comparison',`<span class="tag light">Back to the brief · 8.5 years</span><p>The model estimates <b>${money(budget,2)}</b>, which is ${money(Math.abs(diff),2)} ${diff>0?'above':'below'} your first estimate of ${money(first)}. We have no observed salary for this hypothetical role. We’ll use the six held-out salaries to measure error.</p>`);
 evidence();
}
$('guess').oninput=guess;guess();

function forecast(){
 const x=+$('years').value,amount=predict(model,x);
 const outside=x<lower||x>upper;
 text('yearsLabel',`${x.toFixed(1)} ${x===1?'year':'years'}`);
 text('prediction',money(amount,2));
 text('range',outside?`Extrapolation. ${x.toFixed(1)} years is outside the training range.`:'Within the observed experience range.');
 $('range').classList.toggle('warn',outside);
 text('formula',`${money(model.intercept,2)} + ${money(model.slope,2)} × ${x.toFixed(1)} ≈ ${money(amount,2)}`);
 html('predictChart',chart(model,x));
 [...$('presets').children].forEach(b=>b.setAttribute('aria-pressed',+b.dataset.x===x));
}
for(const x of [0,3.3,8.5,12]){
 const b=document.createElement('button');b.textContent=x+' yrs';b.dataset.x=x;
 b.onclick=()=>{$('years').value=x;forecast()};$('presets').append(b)
}
$('years').oninput=forecast;forecast();

html('scores',metric(test.length,'Test salaries')+metric(money(stats.mae),'MAE','Mean absolute error')+metric(money(stats.rmse),'RMSE','Root mean squared error')+metric(stats.r2.toFixed(3),'R²','Variation explained on test data'));
function inspect(i){
 const r=errors[i];
 [...$('tests').children].forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 html('inspect',`<span class="tag">${r.x.toFixed(1)} years · Source row ${r.id}</span><strong>${money(r.y)} − ${money(r.p,2)} = ${r.e<0?'−':'+'}${money(Math.abs(r.e),2)}</strong><p>The model ${r.e<0?'overestimated':'underestimated'} this salary by ${money(Math.abs(r.e),2)}. ${Math.abs(r.e)>+$('limit').value?'That exceeds':'That falls within'} the selected tolerance.</p>`);
}
const peak=errors.reduce((i,r,j)=>Math.abs(r.e)>Math.abs(errors[i].e)?j:i,0);
errors.forEach((r,i)=>{
 const b=document.createElement('button');
 const width=Math.abs(r.e)*50/12000;
 b.innerHTML=`<b>${r.x.toFixed(1)}</b><span>${money(r.y)}</span><span>${money(r.p)}</span><span>${signed(r.e)}</span><span class="track" aria-hidden="true"><i class="${r.e<0?'over':'underestimate'}" style="width:${width}%"></i></span><span class="check"></span>`;
 b.onclick=()=>inspect(i);$('tests').append(b)
});
function testResults(){
 const limit=+$('limit').value,within=errors.filter(r=>Math.abs(r.e)<=limit).length;
 text('limitValue','±'+money(limit));
 html('within',`<strong>${within} of ${test.length}</strong><span>within tolerance</span>`);
 const buttons=[...$('tests').children];
 buttons.forEach((b,i)=>{
   const ok=Math.abs(errors[i].e)<=limit;
   b.lastElementChild.textContent=ok?'Yes':'No';b.classList.toggle('ok',ok);
 });
 const i=buttons.findIndex(b=>b.getAttribute('aria-pressed')==='true');
 inspect(i<0?peak:i);evidence();
}
$('limit').oninput=testResults;testResults();
action('export',()=>{
 const limit=+$('limit').value;
 const lines=errors.map(r=>[r.id,r.x.toFixed(1),r.y,r.p.toFixed(2),r.e.toFixed(2),limit,Math.abs(r.e)<=limit].join(','));
 save('salary-test-results.csv',['row_id,YearsExperience,Salary,predicted,residual,tolerance,within_tolerance',...lines].join('\r\n'),'text/csv;charset=utf-8');
});
const twins=[...train,...test].filter(r=>r.x.toFixed(1)==='3.3');
html('twins',twins.map((r,i)=>metric(money(r.y),`Recorded salary ${i+1}`,`Source row ${r.id}`)).join('')+metric(money(predict(model,3.3),2),'Prediction for both','3.3 years of experience'));
action('save',()=>save('salary-planning-brief.txt',`Salary planning · Classroom exercise\n\n${$('evidence').textContent}\n\n${$('notes').value.trim()}\n\nMethod: simple linear regression on 24 training rows, 6 held out, seed 42.\nAssumption: annual dollars for illustration only. The source does not specify a currency or period.\nData: https://www.kaggle.com/datasets/abhishek14398/salary-dataset-simple-linear-regression`,'text/plain;charset=utf-8'));
handleScroll();
