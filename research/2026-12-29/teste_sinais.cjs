// Runs only the repository's own script against data-only exports, offline.
"use strict";
const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const template=fs.readFileSync(__dirname+"/sinais.html","utf8");
const data=fs.readFileSync(process.argv[2],"utf8");
const [prefix,suffix]=template.split("__RUST_TABLES__");
assert.ok(data.startsWith(prefix) && data.endsWith(suffix));
const matrices=JSON.parse(data.slice(prefix.length,-suffix.length));
const elements=new Map(Array.from(template.matchAll(/\sid="([^"]+)"/g),m=>[m[1],{
    id:m[1], value:0, innerHTML:"",textContent:"",setAttribute(k,v){this[k]=v;},
    addEventListener(k,e){this[k]=e;}
}]));
function node(id){const item=elements.get(id);assert.ok(item,id);return item;}
const ctx=vm.createContext({document:{getElementById:node}});
const script=template.split("<script>")[1].split("</script>")[0].replace("__RUST_TABLES__",JSON.stringify(matrices));
vm.runInContext(script,ctx,{timeout:3000});
const k=node("knob");
let n=0;
for(let scene=0;scene<=1;scene++){
    node("mode"+scene).onclick();
    assert.equal(node("mode"+scene)["aria-pressed"],"true");
    for(let x=k.min;x<=k.max;x++){
        k.value=x;
        k.input();
        const score=node("score"),plot=node("plot").innerHTML;
        const good=scene?x>=488:x>=3;
        assert.equal(score.className,good?"gain good":"gain bad");
        assert.ok(!/undefined|NaN|Infinity/.test(plot+node("rows").innerHTML+score.textContent));
        assert.match(plot,/<circle cx=/);
        assert.equal(node("rows").innerHTML.match(/<tr/g).length,7);
        assert.ok(k["aria-valuetext"].length>1);
        n++;
    }
    node("flat").onclick();assert.equal(node("score").className,"gain bad");
    node("reverse").onclick();assert.equal(node("score").className,"gain bad");
    node("reset").onclick();assert.equal(node("score").className,"gain good");
    assert.equal(node("score").textContent,scene?"+0.481%":"+0.595%");
}
assert.equal(n,227);
console.log(n,"interactive settings checked, both initial values, reversed cases and buttons ok");
