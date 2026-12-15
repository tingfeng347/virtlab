"""Pair the actual Qt captures with the matching files in the design folder."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs/原型图/GUI"

PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VirtLab · 原型与实拍</title>
<style>
:root{color-scheme:dark;font:15px/1.5 system-ui,"PingFang SC",sans-serif;background:#141519;color:#eef0f1}
*{box-sizing:border-box}
body{margin:0}
header,nav,.links,.buttons,footer{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header{background:#202126;border-bottom:1px solid #42444a;padding:14px 2vw;justify-content:space-between}
b{font-size:18px} b i{color:#f78721;margin-right:7px;font-size:21px}
button,select{font:inherit;border:1px solid #50535b;background:#282a2e;border-radius:5px;color:inherit;
 padding:6px 12px;cursor:pointer}
button:hover,select:hover{border-color:#f78721}
button[aria-pressed=true]{background:#f78721;color:#151619;border-color:#f78721;font-weight:600}
select{max-width:77vw}
main{padding:18px 2vw}
.links{justify-content:space-between;margin-bottom:12px}
#count,footer,#size{color:#b6bcc9;font-size:14px;font-variant-numeric:tabular-nums}
a{color:#b3d5fa;text-decoration:none}a:hover{text-decoration:underline}
#images{display:grid;gap:14px;grid-template-columns:1fr 1fr}
figure{margin:0;min-width:0}
figcaption{margin:0 0 6px;color:#dee2eb}
img{width:100%;height:auto;display:block}
#images[data-mode=actual],#images[data-mode=design],#images[data-mode=wipe]{grid-template-columns:1fr;
 max-width:min(1586px,calc((100vh - 207px) * 1.599));margin:auto}
#images[data-mode=actual] #design,#images[data-mode=design] #actual{display:none}
#images[data-mode=wipe]{position:relative;gap:0}
#images[data-mode=wipe] figure{grid-row:1;grid-column:1}
#images[data-mode=wipe] figcaption{display:none}
#images[data-mode=wipe] #actual{clip-path:inset(0 0 0 var(--cut))}
#images[data-mode=wipe]::after{content:'';position:absolute;left:var(--cut);bottom:0;top:0;
 background:#f78721;width:2px;pointer-events:none}
#range{align-items:center;justify-content:center;gap:15px;margin-top:10px;display:flex}
#range[hidden]{display:none}input{width:min(55%,840px);accent-color:#f78721}
footer{margin-top:15px;justify-content:space-between}
@media(max-width:880px){#images{grid-template-columns:1fr}#images[data-mode]{max-width:100%}}
</style>
<header><b><i>V</i> VirtLab　原型与实拍</b>
<nav aria-label="页面选择">
<button type="button" id="prev" title="上一个（左方向键）">←</button>
<select id="pages" aria-label="界面状态"></select>
<button type="button" id="next" title="下一个（右方向键）">→</button>
<span id="count"></span>
</nav>
<div class="buttons" aria-label="对照方式">
<button type="button" data-view="pair" aria-pressed="true">并排</button>
<button type="button" data-view="wipe" aria-pressed="false">滑动对照</button>
<button type="button" data-view="actual" aria-pressed="false">实拍</button>
<button type="button" data-view="design" aria-pressed="false">原型</button>
</div>
</header>
<main>
<div class="links"><span id="size" aria-live="polite"></span>
<div class="buttons"><a id="openDesign" target="_blank" rel="noopener">打开原型原图 ↗</a>
<a id="openActual" target="_blank" rel="noopener">打开实拍原图 ↗</a></div></div>
<section id="images" data-mode="pair" style="--cut:50%">
<figure id="design"><figcaption>页面原型</figcaption><img alt="页面原型"></figure>
<figure id="actual"><figcaption>应用实拍 · Qt 离屏渲染</figcaption><img alt="应用实拍"></figure>
</section>
<label id="range" hidden>左侧原型<input id="slider" type="range" min="0" max="100" value="50">右侧实拍</label>
<footer><span>用 ← → 切换页面。实拍使用本地仿真数据，机器人姿态、记录编号、曲线和指标会与示意图有差异。</span>
<a href="geometry.json" target="_blank" rel="noopener">查看窗口尺寸与面板位置 ↗</a></footer>
</main>
<script>
const entries=__ENTRIES__;
const $=id=>document.getElementById(id);
const pages=$('pages'),images=$('images');
entries.forEach((item,i)=>pages.add(new Option(item.name,i)));
function show(n){
  n=(n+entries.length)%entries.length;
  const item=entries[n];
  pages.selectedIndex=n;
  $('count').textContent=(n+1)+' / '+entries.length;
  $('size').textContent=item.name+'　·　'+item.size;
  for(const key of ['design','actual']){
    $(key).querySelector('img').src=item[key];
    $('open'+key.charAt(0).toUpperCase()+key.slice(1)).href=item[key];
  }
  document.title='VirtLab · '+item.name;
  if(location.hash!=='#'+(n+1)) location.replace('#'+(n+1));
}
const update=()=>show(Math.max(0,Math.min(entries.length-1,parseInt(location.hash.slice(1),10)-1||0)));
pages.onchange=()=>show(pages.selectedIndex);
$('prev').onclick=()=>show(pages.selectedIndex-1);
$('next').onclick=()=>show(pages.selectedIndex+1);
window.onhashchange=update;
window.addEventListener('keydown',e=>{
 if(e.target.matches('input,select')||e.ctrlKey||e.metaKey||e.altKey)return;
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
   e.preventDefault();show(pages.selectedIndex+(e.key==='ArrowRight'?1:-1));
 }
});
const views=document.querySelectorAll('button[data-view]');
views.forEach(button=>button.onclick=()=>{
 const mode=button.dataset.view;
 images.dataset.mode=mode;
 views.forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
 $('range').hidden=mode!=='wipe';
});
$('slider').oninput=e=>images.style.setProperty('--cut',e.target.value+'%');
update();
</script>
</html>"""


def gallery(directory, design=DESIGN):
    directory = Path(directory).resolve()
    references = {p.name: p for p in design.glob("*.png")}
    geometry = json.loads((directory / "geometry.json").read_bytes())
    if len(geometry) != len(references) or {row["file"] for row in geometry} != references.keys():
        raise ValueError("Expected exactly one matching Qt capture per prototype")
    entries = []
    for row in sorted(geometry, key=lambda r: (r["file"][:2], r["theme"], r["agent"])):
        actual = directory / row["file"]
        ref = references[actual.name]
        with Image.open(actual) as im:
            if im.size != (row["width"], row["height"]):
                raise ValueError(f"Unexpected capture size: {actual}")
            im.verify()
        with Image.open(ref) as im:
            rw, rh = im.size
            im.verify()
        entries.append(
            {
                "name": actual.stem.replace("-", " · "),
                "design": quote(Path(os.path.relpath(ref, directory)).as_posix()),
                "actual": quote(actual.name),
                "size": f"原型 {rw} × {rh}　实拍 {row['width']} × {row['height']}",
            }
        )
    output = directory / "index.html"
    data = json.dumps(entries, ensure_ascii=False).replace("<", r"\u003c")
    output.write_text(PAGE.replace("__ENTRIES__", data), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("captures", type=Path)
    print(gallery(parser.parse_args().captures))
