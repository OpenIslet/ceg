#set document(date: none)
#set page(width: 166mm,height: 67mm,margin:(x:4mm,y:3mm),fill:white)
#set text(font:"Libertinus Serif",size:9pt,fill:rgb("#142633"))
#set par(leading:0pt,spacing:0pt)
#let ink = rgb("#154969")
#let sea = rgb("#087661")
#let quiet = rgb("#526472")
#let gridbg = rgb("#e6edf0")
#let metric(n,d,col)={
  let pct = 100 * n / d
  let rounded = calc.round(pct,digits:1)
  let label= if n==0 {"0%"} else if n==d {"100%"} else {str(rounded) + "%"}
  grid(columns:(1fr,32pt),gutter:4pt,align:(left+horizon,right+horizon),
    box(width:100%,height:7pt,fill:gridbg,if n>0 {rect(width:pct*1%,height:7pt,fill:col)}),
    text(fill:col,weight:"bold",label))
}
#let hdr(t,b,c)=stack(spacing:2pt,text(weight:"bold",size:10pt,fill:c,t),text(size:8pt,fill:quiet,b))
#let data=(("Citation only",0,410),("Study numerals",106,363),("Permissive prose",1018,360),("Strict prose",1161,310),("Full verifier",1521,310))
#grid(columns:(31mm,1fr,1fr),column-gutter:4mm,rows:(12mm,8.9mm,8.9mm,8.9mm,8.9mm,8.9mm),align:left+horizon,
  hdr("Strategy","Synthetic cases",rgb("#142633")),
  hdr("Flawed cases rejected","1,521 challenges",ink),
  hdr("Valid cases accepted","410 controls",sea),
  ..data.map(r => (text(weight:if r.at(0)=="Full verifier" {"bold"} else {"regular"},r.at(0)),metric(r.at(1),1521,ink),metric(r.at(2),410,sea))).flatten())
