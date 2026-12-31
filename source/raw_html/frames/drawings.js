// Independently fitted orthographic views. Read dimensions, not paper scale.
export function drawings(d, g, m, size, keyWood) {
  function dim(x, y, length, value, vertical = false) {
    return `<g transform="translate(${x} ${y}) rotate(${vertical ? -90 : 0})">
   <path d="M0 -7v14M0 0H${length}m0 -7v14M-4 4l8 -8M${length - 4} 4l8 -8" stroke="#496658" fill="none"/>
   <text x="${length / 2}" y="-7" text-anchor="middle">${m(value)}</text></g>`
  }
  function glazing() {
    const scale = Math.min(213 / g.glass[0], 264 / g.glass[1])
    const [w, h] = g.glass.map((n) => n * scale)
    return `<svg viewBox="0 0 620 390" aria-label="Glass and backing, same cut size">
    <defs><pattern id="glass-hatch" width="19" height="19" patternUnits="userSpaceOnUse">
    <rect width="19" height="19" fill="#e9f5f7"/>
    <path d="M0 0L19 19M19 0L0 19" stroke="#86b5c3" stroke-width="1"/></pattern></defs>
    <g transform="translate(${137 - w / 2} ${186 - h / 2})">
    <rect width="${w}" height="${h}" fill="url(#glass-hatch)" stroke="#477b89" stroke-width="2"/>
    <rect class="stock" x="310" width="${w}" height="${h}"/>
    ${dim(0, -17, w, g.glass[0])}${dim(w + 34, h, h, g.glass[1], true)}
    ${dim(310, -17, w, g.glass[0])}${dim(310 + w + 34, h, h, g.glass[1], true)}</g>
    <g text-anchor="middle" font-size="20"><text x="137" y="358">Glass</text><text x="447" y="358">Backing</text></g></svg>`
  }
  function panel(pair, inside, view) {
    const scale = Math.min(440 / pair[0], 290 / pair[1])
    const [w, h] = pair.map((n) => n * scale)
    const a = ((pair[0] - inside[0]) * scale) / 2
    const b = ((pair[1] - inside[1]) * scale) / 2
    const back = view === "rear"
    const ledge = back ? d.rabbet * scale : 0
    const innerW = w - 2 * a,
      innerH = h - 2 * b
    return `<svg viewBox="0 0 620 390">
   <g transform="translate(${310 - w / 2} ${196 - h / 2})">
   <rect class="stock" width="${w}" height="${h}"/>
   ${
     back
       ? `<rect class="pocket" x="${a}" y="${b}" width="${innerW}" height="${innerH}"/>
   <path d="M${a} ${h - b}V${h + 32}M${w - a} ${h - b}V${h + 32}M${a} ${b}H-23M${a} ${h - b}H-23" stroke="#496658" fill="none"/>`
       : ""
   }
   <rect x="${a + ledge}" y="${b + ledge}" width="${innerW - 2 * ledge}" height="${innerH - 2 * ledge}" fill="white" stroke="currentColor"/>
   ${view ? `<path d="M0 0l${a + ledge} ${b + ledge}M${w} 0l${-a - ledge} ${b + ledge}M0 ${h}l${a + ledge} ${-b - ledge}M${w} ${h}l${-a - ledge} ${-b - ledge}" stroke="currentColor"/>` : ""}
   ${dim(a, h + 27, innerW, inside[0])}
   ${dim(-18, h - b, innerH, inside[1], true)}
   ${back ? "" : dim(0, -18, w, pair[0]) + dim(w + 31, h, h, pair[1], true)}
   </g></svg>`
  }
  function page(title, content, kind = "panel") {
    return `<article class="drawing ${kind}"><small>MITER · ${size(g.outer)} · NOT TO SCALE</small><h2>${title}</h2>${content}</article>`
  }
  const rear = g.sight.map((n) => n + 2 * d.rabbet)
  const splineCenters = Array.from(
    { length: d.splines || 0 },
    (_, i) => (d.depth * (i + 1)) / (d.splines + 1),
  )
  function edgeSlots(length, height) {
    return splineCenters
      .map((center) => {
        const y = ((center - d.kerf / 2) / d.depth) * height
        const thickness = (d.kerf / d.depth) * height
        const run = (d.run / length) * 500
        return `<rect x="0" y="${y}" width="${run}" height="${thickness}" fill="#846443" stroke="#40352c"/>
   <rect x="${500 - run}" y="${y}" width="${run}" height="${thickness}" fill="#846443" stroke="#40352c"/>`
      })
      .join("")
  }
  const cornerScale = 140 / Math.max(d.face, d.run || 0)
  const cornerFace = d.face * cornerScale
  const cornerRun = (d.run || 0) * cornerScale
  function endSection() {
    const scale = Math.min(204 / d.face, 155 / d.depth)
    const w = d.face * scale,
      h = d.depth * scale
    const shoulder = w - d.rabbet * scale,
      seat = d.recess * scale
    return `<div class="end-section"><h3>End section · rear up, inside edge right</h3>
    <svg viewBox="0 0 620 248" aria-label="Enlarged rabbet cross section">
    <g transform="translate(67 43)">
    <path class="stock" d="M0 0H${shoulder}V${seat}H${w}V${h}H0Z"/>
    <path d="M${shoulder} 0H${w}V${seat}" fill="none" stroke="#917452" stroke-dasharray="5 4"/>
    <path d="M${shoulder} -9v-14m0 7H${w}m0 7v-14M${w + 10} 0h14m-7 0V${seat}m-7 0h14" fill="none" stroke="currentColor"/>
    <path d="M${(shoulder + w) / 2} -16H257L281 8H294M${w + 17} ${seat / 2}H256L281 90H294" fill="none" stroke="currentColor"/>
    <text x="306" y="13">Rabbet width</text><text x="306" y="40" font-weight="bold">${m(d.rabbet)}</text>
    <text x="306" y="95">Rabbet depth</text><text x="306" y="122" font-weight="bold">${m(d.recess)}</text>
    ${dim(0, h + 33, w, d.face)}${dim(-16, h, h, d.depth, true)}
    </g></svg></div>`
  }
  function member(i) {
    const long = g.outer[i],
      short = g.sight[i]
    const f = Math.min(110, (500 * d.face) / long),
      r = (f * d.rabbet) / d.face
    const h = Math.min(72, (500 * d.depth) / long)
    const notch = (h * d.recess) / d.depth
    return page(
      i ? "Stiles · left & right" : "Rails · top & bottom",
      `
   Cut two · ${size([d.face, d.depth])} stock · opposing 45° miters
   <h3>Rear face · rabbet on inside edge</h3>
   <svg viewBox="0 0 620 ${f + 120}"><g transform="translate(60 49)">
   <path class="stock" d="M0 0H500L${500 - f} ${f}H${f}Z"/>
   <path class="pocket" d="M${f - r} ${f - r}H${500 - f + r}L${500 - f} ${f}H${f}Z"/>
   ${dim(0, -16, 500, long)}
   ${dim(f, f + 34, 500 - 2 * f, short)}${dim(536, f, f, d.face, true)}
   </g></svg>
   <h3>Outside edge · hidden rabbet dashed</h3>
   <svg viewBox="0 0 620 ${h + 98}"><g transform="translate(60 46)">
   <rect class="stock" width="500" height="${h}"/>
   ${edgeSlots(long, h)}
   <path d="M${f - r} 0v${notch}H${500 - f + r}V0" stroke="#594d42" fill="none" stroke-dasharray="5 4"/>
   ${dim(0, -14, 500, long)}${dim(f - r, h + 32, 500 - 2 * (f - r), rear[i])}${dim(536, h, h, d.depth, true)}</g></svg>
   ${endSection()}
   Long points ${m(long)} · short points ${m(short)} · rabbet shoulder ${m(rear[i])}.
   <p>Mill a ${m(d.rabbet)} wide × ${m(d.recess)} deep rabbet on the rear before mitering.</p>`,
      "member",
    )
  }
  return [
    page(
      "Assembly",
      `<div class="views"><div><h3>Front · sight opening</h3>${panel(g.outer, g.sight, "front")}</div>
 <div><h3>Rear · rabbet shoulder to shoulder</h3>${panel(g.outer, rear, "rear")}</div></div>
 <p>Center the glass with ${m(d.gap)} clearance on each edge. Check that both diagonals match before glue-up.</p>`,
      "assembly",
    ),
    member(0),
    member(1),
    splineCenters.length
      ? page(
          "Corner splines",
          `<div class="key-plan"><div><p>After the miter glue-up, cut ${d.splines} slot${d.splines === 1 ? "" : "s"} per corner. Use ${keyWood} spline stock, ${m(d.kerf)} thick to fit the kerf.</p>
   <h3>Corner plan · one slot, viewed from front</h3>
   <svg viewBox="0 0 620 300"><g transform="translate(130 40)">
   <path class="stock" d="M0 220V0H350V${cornerFace}H${cornerFace}V220Z"/>
   <path d="M0 0L${cornerFace} ${cornerFace}" stroke="#564531" stroke-width="2"/>
   <path d="M${cornerRun} 0L0 ${cornerRun}" stroke="#40352c" stroke-width="3"/>
   ${dim(0, -16, cornerRun, d.run)}${dim(-18, cornerRun, cornerRun, d.run, true)}
   <text x="178" y="180" font-size="16">slot across miter</text>
   <path d="M175 172L${cornerRun / 2} ${cornerRun / 2}" stroke="#496658" fill="none"/>
   </g></svg></div>
   <div><p>45° jig · Cut across the miter, ${m(d.run / Math.SQRT2)} deep from the corner. Confirm the stop with a test cut.</p>
   <p>Slot centers from the rear face: ${splineCenters.map(m).join(", ")}. Run the grain across the miter. Glue proud and trim flush after curing.</p></div></div>`,
          "keys",
        )
      : "",
    page(
      "Glass & backing",
      `${glazing()}Glass ${m(d.glass)} thick · backing ${m(d.back)} thick.${d.spacer ? " Spacer: " + m(d.spacer) + "." : ""}
 <p>Print: ${size(g.art)} · ${m(d.paper)} thick.</p>
 ${d.mount === 1 && g.boardInsets.some((n) => n > 1e-7) ? `Center on backing: ${m(g.boardInsets[0])} sides · ${m(g.boardInsets[1])} top/bottom.` : ""}`,
    ),
    d.mount === 1
      ? ""
      : page(
          d.mount ? "Float mount" : "Mat board",
          `${panel(g.glass, d.mount ? g.art : g.window)}
 ${d.mount ? "Center the print; do not cut a window." : "Cut a centered window with " + m(d.overlap) + " print overlap per edge."}
 <p>From board edges: ${m(g.boardInsets[0])} sides · ${m(g.boardInsets[1])} top/bottom · board thickness ${m(d.board)}.</p>`,
        ),
  ].join("")
}
