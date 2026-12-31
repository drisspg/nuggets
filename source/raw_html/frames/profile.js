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
    return `<g data-key="${key}" fill="#476759" stroke="#476759"><path d="${path}" fill="none"/><circle cx="${px}" cy="${py}" r="2.4"/></g>`
  }
  const mid = (shoulder + right) / 2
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
     ? `<g data-key="gap" stroke="#568084" stroke-width=".8">
 <path fill="#b9dee3ad" d="M${edge} ${seat - pane}l61 -38H298l-61 38Z"/>
 <path fill="#91babe" d="M${edge} ${seat - pane}H237v${pane}H${edge}Z"/>
 <path fill="#789da0" d="M237 ${seat - pane}l61 -38v${pane}l-61 38Z"/></g>`
     : ""
 }
 ${line("depth", `M${x - 6} ${y}h-13m6 0V${bottom}m-6 0h13M${x - 13} 184H29V62`, x - 13, 184)}
 ${line("face", `M${x} ${bottom + 6}v12m0 -6H${right}m0 -6v12M132 ${bottom + 12}v9L75 277`, 132, bottom + 12)}
 ${line("rabbet", `M${shoulder + dx} ${y + dy - 4}v-10m0 5H${right + dx}m0 -5v10M${mid + dx} ${y + dy - 9}L244 62`, mid + dx, y + dy - 9)}
 ${line("recess", `M${right + 6} ${y}h14m-7 0V${seat}m-7 0h14M${right + 13} ${(y + seat) / 2}H285V274`, right + 13, (y + seat) / 2)}
 </svg>`
}
