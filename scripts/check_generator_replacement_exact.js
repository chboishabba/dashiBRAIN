// Independent integer reference; not execution of the Torch module.
// Executed 2026-12-02: 200 cases, 9560 edge checks, 1240 row-action
// update checks and 9560 generator-gradient coefficients, all exact.
// Classical circulant/character algebra; DASHI application to Johl Brown's
// rotational memory proposal. See malecns_generator_learning_p0_20261202.md.
let cases=0,edgeChecks=0,updateChecks=0,gradientChecks=0;
for(const [a,b] of [[2,1],[3,1],[8,1],[9,1],[3,3]]){
 const q=a*b;
 const sh=(r,c)=>(((Math.floor(r/b)-Math.floor(c/b)+a)%a)*b+(r%b-c%b+b)%b);
 for(let seed=0;seed<40;seed++){
  const g=Array.from({length:q},(_,k)=>(k+seed)%7-3);
  const x=Array.from({length:q},(_,k)=>(k*3+seed)%11-5);
  const replacement=(r,c)=>(r*7+c*3+seed)%5===0;
  const z=(r,c)=>(r+c+seed)%9-4;
  for(let r=0;r<q;r++){
   let dense=0,codec=0,patched=0,expected=0;
   let gradient=Array(q).fill(0),gradientExpected=Array(q).fill(0);
   for(let c=0;c<q;c++){
    const k=sh(r,c),exc=replacement(r,c),v=exc?z(r,c):g[k];
    dense+=v*x[c];codec+=g[k]*x[c]+(exc?(z(r,c)-g[k])*x[c]:0);
    patched+=(g[k]+1)*x[c]+(exc?(z(r,c)-g[k]-1)*x[c]:0);
    expected+=(exc?z(r,c):g[k]+1)*x[c];
    gradient[k]+=x[c];if(exc)gradient[k]-=x[c];else gradientExpected[k]+=x[c];
    edgeChecks++;
   }
   if(dense!==codec||patched!==expected||gradient.some((v,k)=>v!==gradientExpected[k]))throw Error("identity failed");
   updateChecks++;gradientChecks+=q;
  }
  cases++;
 }
}
console.log({cases,edgeChecks,updateChecks,gradientChecks,allExact:true});
