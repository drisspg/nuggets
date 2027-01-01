// Axonometric extrusion, rear up so the glass seat is visible. Dimensions
// share one scale in the end plane; length along the rail is illustrative.
export function profile(d, wood) {
  const scale = Math.min(132 / d.face, 126 / d.depth)
  const w = d.face * scale,
    h = d.depth * scale
  const x = 132 - w / 2,
    y = 184 - h / 2
  const right = x + w,
    bottom = y + h
  const shoulder = right - Math.min(w, d.rabbet * scale)
  const seat = y + Math.min(h, d.recess * scale)
  const edge = shoulder + Math.min(right - shoulder, d.gap * scale)
  const pane = Math.min(d.glass * scale, seat - y)
  const dx = 61,
    dy = -38
  // Set the pane back along the rail to expose the seat at the cut end.
  const run = 0.4
  const glassDx = dx * run
  const glassDy = dy * run
  const glassEnd = 237
  function top(left, level, end, key, tone) {
    return `<g data-key="${key}" transform="matrix(1 0 ${dx / 38} -1 ${left} ${level})">
 <rect width="${end - left}" height="38" fill="url(#grain)"/>
 <rect width="${end - left}" height="38" fill="${tone}"/></g>`
  }
  function side(left, start, end, key) {
    return `<g data-key="${key}" transform="matrix(1 ${dy / dx} 0 1 ${left} ${start})">
 <rect width="61" height="${end - start}" fill="url(#grain)"/>
 <rect width="61" height="${end - start}" fill="#1a0f0780"/></g>`
  }
  function line(key, path, px, py) {
    // Outline the dimensions that sit directly on the wood.
    const outline = key === "rabbet" || key === "recess"
    return `<g data-key="${key}" fill="var(--green)" stroke="var(--green)" stroke-linejoin="round">
 ${
   outline
     ? `<path d="${path}" fill="none" stroke="var(--panel)" stroke-width="3"/>
 <circle cx="${px}" cy="${py}" r="4" fill="var(--panel)" stroke="none"/>`
     : ""
 }
 <path d="${path}" fill="none"/><circle cx="${px}" cy="${py}" r="2.4"/></g>`
  }
  const widthX = (shoulder + right) / 2
  const depthY = (y + seat) / 2
  return `<svg viewBox="0 0 320 336" aria-label="Frame section, rear up, glass on the right">
 <defs>
 <pattern id="grain" width="250" height="120" patternUnits="userSpaceOnUse">
 <image href="${wood.image.src}" width="250" height="120" preserveAspectRatio="none"/></pattern>
 <pattern id="endgrain" width="250" height="120" patternUnits="userSpaceOnUse" patternTransform="rotate(66)">
 <rect width="250" height="120" fill="url(#grain)"/></pattern>
 </defs>
 <g stroke="#38231055" stroke-width=".65" stroke-linejoin="round">
 ${top(x, y, shoulder, "depth", "#fff3cb29")}
 ${side(shoulder, y, seat, "recess")}
 ${top(shoulder, seat, right, "rabbet", "#25120233")}
 ${side(right, seat, bottom, "face")}
 <path data-key="face" fill="url(#endgrain)" d="M${x} ${y}H${shoulder}V${seat}H${right}V${bottom}H${x}Z"/>
 </g>
 ${
   pane
     ? `<g data-key="gap" transform="translate(${dx - glassDx} ${seat + dy - glassDy})" stroke="#568084" stroke-width=".8">
 <path d="M${shoulder} -2v4m0 -2H${edge}m0 -2v4" stroke="var(--panel)" stroke-width="1.2"/>
 <path fill="#b9dee3ad" d="M${edge} ${-pane}l${glassDx} ${glassDy}H${glassEnd + glassDx}l${-glassDx} ${-glassDy}Z"/>
 <path fill="#91babe" d="M${edge} ${-pane}H${glassEnd}V0H${edge}Z"/>
 <path fill="#789da0" d="M${glassEnd} ${-pane}l${glassDx} ${glassDy}v${pane}L${glassEnd} 0Z"/></g>`
     : ""
 }
 ${line("depth", `M${x - 6} ${y}h-13m6 0V${bottom}m-6 0h13M${x - 13} 184H29V62`, x - 13, 184)}
 ${line("face", `M${x} ${bottom + 6}v12m0 -6H${right}m0 -6v12M132 ${bottom + 12}v9L75 277`, 132, bottom + 12)}
 ${line("rabbet", `M${shoulder} ${seat}H${right}m0 -5v10M${widthX} ${seat}V${seat + 9}H245V276`, widthX, seat)}
 ${line("recess", `M${shoulder - 5} ${y}h10m-5 0V${seat}M${shoulder} ${depthY}L${shoulder + 16} ${depthY - 18}V${y + dy - 7}L244 62`, shoulder, depthY)}
 </svg>`
}
