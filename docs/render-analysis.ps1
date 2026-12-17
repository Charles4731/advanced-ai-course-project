#requires -Version 7.0
# 只排版已有分析稿和图表，可离线阅读。数值分析在实验机上运行。
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PSScriptRoot) 'outputs'
$body = (ConvertFrom-Markdown -LiteralPath (Join-Path $PSScriptRoot '实验结果分析.md')).Html
$figures = [ordered]@{
    'analysis/milestones.png' = '训练中首次到达终点与连续达标'
    'approximate/learning.png' = '九张地图上的平均回报学习曲线'
    'vi/convergence.png' = '价值迭代的收敛过程'
    'analysis/visits.png' = '四组策略在回折图上的到访范围'
    'approximate/sensitivity.png' = '完整近似法的参数敏感性'
    'tabular/sensitivity.png' = '表格法的参数敏感性'
}
$i = 0
foreach ($name in $figures.Keys) {
    $i++
    $src = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Join-Path $root $name)))
    $label = $figures[$name]
    $body = $body.Replace("<!-- figure:$name -->", @"
<figure><img alt="$label" src="data:image/png;base64,$src"><figcaption>图 $i　$label</figcaption></figure>
"@)
}
$body = $body.Replace('<table>', '<div class="scroll"><table>').Replace('</table>', '</table></div>')
$headings = [regex]::Matches($body, '<h2 id="([^"]+)">([^<]+)</h2>')
$links = foreach ($h in $headings) {
    '<a href="#' + $h.Groups[1].Value + '">' + $h.Groups[2].Value + '</a>'
}
$html = @"
<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gridworld 实验结果分析 · 高级人工智能</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#20384c;font:17px/1.93 "Microsoft YaHei","PingFang SC",sans-serif}
header{border-top:6px solid #067968;border-bottom:1px solid #d9e4ea;padding:14px 5%;font-size:14px;letter-spacing:.07em;color:#00675c;font-weight:bold}
main{max-width:1260px;margin:auto;display:grid;grid-template-columns:246px minmax(0,1fr);gap:4%;padding:44px 4% 80px}
nav{align-self:start;position:sticky;top:32px;font-size:14px;line-height:1.65;color:#526779}
nav b{display:block;margin-bottom:15px;color:#00675c}
nav a{color:inherit;text-decoration:none;display:block;margin:12px 0;padding-left:9px;border-left:2px solid #e2ebef}
nav a:hover,nav a:focus{border-color:#058374;color:#00675c}
h1,h2,h3{line-height:1.48;text-wrap:balance}h1{font-size:clamp(26px,3vw,38px);margin:0 0 25px;letter-spacing:.015em}
h2{border-top:1px solid #dce5eb;margin:56px 0 16px;padding-top:23px;font-size:25px}h3{font-size:20px;margin-top:32px}
p{margin:.9em 0}strong{color:#00695e}li{margin-bottom:9px}ul{padding-left:1.4em}
.scroll,figure{overflow:auto;margin:26px 0}img{display:block;width:100%;min-width:710px}
figcaption{font-size:14px;text-align:center;color:#596e80;margin-top:9px}
table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
th{color:white;background:#25465a}td,th{padding:8px 10px;text-align:right;border-bottom:1px solid #dce6ec}
td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#f3f7fa}tbody tr:hover{background:#e1f5ed}
code{font-size:.88em;overflow-wrap:anywhere;color:#315971}
@media(max-width:1050px){main{display:block;max-width:900px;padding-top:25px}nav{position:static;margin-bottom:20px}nav a{display:inline-block;margin:3px 15px 3px 0}nav b{display:none}}
@media(max-width:640px){body{font-size:16px}nav{display:none}h2{font-size:21px}}
@media print{nav{display:none}main{display:block;padding:0}body{font-size:11pt}h2,h3{break-after:avoid}figure,table{break-inside:avoid}img{min-width:0}table{font-size:9pt}th{color:#123}td,th{padding:4px}}
</style></head><body><header>高级人工智能　/　Gridworld　/　实验结果分析</header>
<main><nav aria-label="目录"><b>分析目录</b>$links</nav><article>$body</article></main></body></html>
"@
$target = Join-Path $root 'analysis/index.html'
Set-Content -LiteralPath $target -Value $html -Encoding utf8NoBOM
Get-Item -LiteralPath $target | Select-Object FullName, Length
