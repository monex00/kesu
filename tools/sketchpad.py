"""A pad to try the drawing models in a notebook: draw or ask for a drawing, rub out strokes, and have a model draw
what is missing, or what the words ask for.

    pad = Pad({"sketch.pt": (model, dataset, False), "inpaint": (model, dataset, True)})   # True: it knows the mark
"""
import os
import sys
import time

import anywidget
import numpy as np
import traitlets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inpaint import redraw
from strokes import corners

SIDE = 480  # the pad's side in pixels; a drawing asked from nothing fills 70% of it

JS = """
function render({ model, el }) {
  const W = SIDE, add = (tag, props, to) => to.appendChild(Object.assign(document.createElement(tag), props))
  const bar = add('div', {}, el), cv = add('canvas', {width: 2 * W, height: 2 * W}, el), note = add('div', {}, el)
  bar.style.cssText = 'display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:6px;font:13px system-ui'
  cv.style.cssText = `width:${W}px;height:${W}px;border:1px solid #ccc;border-radius:8px;background:#fff;touch-action:none;cursor:crosshair;display:block`
  note.style.cssText = 'font:12px system-ui;color:#777;margin-top:4px'
  const who = add('select', {}, bar)
  for (const n of model.get('models')) add('option', {value: n, textContent: n}, who)
  who.value = model.get('models').at(-1)
  const words = add('input', {placeholder: 'what it is: cat, or cat with hat', size: 26}, bar)
  const go = add('button', {textContent: 'draw'}, bar), tool = add('button', {textContent: 'eraser'}, bar)
  const undo = add('button', {textContent: 'undo'}, bar), clear = add('button', {textContent: 'clear'}, bar)
  for (const b of bar.children) b.style.cssText = 'border:1px solid #bbb;border-radius:6px;padding:3px 10px;background:#fff;color:#1d1d1d'
  let ink = [], fresh = [], gone = [], past = [], cur = null, rub = false, busy = false
  const cx = cv.getContext('2d')
  cx.scale(2, 2), cx.lineWidth = 2, cx.lineCap = cx.lineJoin = 'round'
  const trace = (s, color) => {
    cx.strokeStyle = color, cx.beginPath(), cx.moveTo(...s[0])
    for (const p of s) cx.lineTo(...p)
    cx.stroke()
  }
  const paint = () => {
    cx.clearRect(0, 0, W, W)
    for (const s of gone) trace(s, '#eeeeee')
    for (const s of ink) trace(s, '#1d1d1d')
    for (const s of fresh) trace(s, '#d6336c')
    if (cur && !rub) trace(cur, '#1d1d1d')
  }
  const keep = () => past.push([ink, fresh, gone])
  const at = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * W / r.height] }
  const near = (s, [x, y]) => s.some(([a, b], i) => {
    const [c, d] = s[Math.max(0, i - 1)], L = (a - c) ** 2 + (b - d) ** 2
    const t = L ? Math.min(1, Math.max(0, ((x - c) * (a - c) + (y - d) * (b - d)) / L)) : 0
    return Math.hypot(x - c - t * (a - c), y - d - t * (b - d)) < 8
  })
  const erase = p => {  // whole strokes: the model is taught with whole strokes missing
    const hit = [...ink, ...fresh].filter(s => near(s, p))
    if (!hit.length) return
    gone = [...gone, ...hit], ink = ink.filter(s => !hit.includes(s)), fresh = fresh.filter(s => !hit.includes(s))
  }
  cv.onpointerdown = e => {
    if (busy) return
    keep(), cur = [at(e)]
    try { cv.setPointerCapture(e.pointerId) } catch {}
    if (rub) erase(cur[0])
    paint()
  }
  cv.onpointermove = e => {
    if (!cur) return
    const p = at(e), q = cur.at(-1), n = rub ? Math.ceil(Math.hypot(p[0] - q[0], p[1] - q[1]) / 6) : 0
    for (let k = 1; k <= n; k++) erase([q[0] + (p[0] - q[0]) * k / n, q[1] + (p[1] - q[1]) * k / n])  // a fast eraser skips nothing
    cur.push(p), paint()
  }
  cv.onpointerup = cv.onpointercancel = () => {
    if (cur && !rub && cur.length > 1) ink = [...ink, cur]
    cur = null, paint()
  }
  tool.onclick = () => { rub = !rub, tool.style.background = rub ? '#ffd8e4' : '#fff' }
  undo.onclick = () => { if (past.length) [ink, fresh, gone] = past.pop(), paint() }
  clear.onclick = () => { keep(), ink = [], fresh = [], gone = [], paint() }
  go.onclick = () => {
    if (busy) return
    keep(), ink = [...ink, ...fresh], fresh = [], busy = true, note.textContent = 'drawing\\u2026', paint()
    model.set('ask', {n: Date.now(), model: who.value, words: words.value, kept: ink, gone})
    model.save_changes()
  }
  words.onkeydown = e => { if (e.key === 'Enter') go.click() }
  model.on('change:answer', () => {
    const a = model.get('answer')
    busy = false, note.textContent = a.note, fresh = a.strokes
    if (a.strokes.length) gone = []
    paint()
  })
  paint()
}
export default { render }
"""


def frame(strokes):
    # the model's frame for ink on the pad: the middle and the longer side of everything drawn, or the middle of the pad
    if not strokes:
        return np.array([SIDE / 2, SIDE / 2]), 0.7 * SIDE
    p = np.concatenate(strokes)
    return (p.min(0) + p.max(0)) / 2, max(np.ptp(p, 0).max(), 40.0)


class Pad(anywidget.AnyWidget):
    _esm = JS.replace("SIDE", str(SIDE))
    models = traitlets.List().tag(sync=True)
    ask = traitlets.Dict().tag(sync=True)
    answer = traitlets.Dict().tag(sync=True)

    def __init__(self, models, **kw):
        self.by_name = models
        super().__init__(models=list(models), **kw)
        self.observe(lambda change: self.reply(change["new"]), names="ask")

    def reply(self, ask):
        t0 = time.time()
        try:
            new = self.draw(ask)
            note = f"{len(new)} strokes in {time.time() - t0:.1f} s" if new else "the model added nothing: ask again, or change the words"
        except Exception as e:
            new, note = [], f"{type(e).__name__}: {e}"
        self.answer = {"n": ask["n"], "strokes": [np.round(s, 1).tolist() for s in new], "note": note}

    def draw(self, ask):
        model, dataset, mark = self.by_name[ask["model"]]
        kept, gone = ([np.array(s, float) for s in ask[k] if len(s) > 1] for k in ("kept", "gone"))
        mid, side = frame(kept + gone)
        # a pen leaves a point every few pixels; the drawings the model learned from keep only the corners
        plain = [s[sorted(corners(s, 2 * side / 255))] for s in kept]
        new = redraw(model, dataset, [(s - mid) / side for s in plain], ask["words"].strip(), seed=ask["n"] % 2 ** 31, mark=mark)
        return [s[:, :2] * side + mid for s in new if len(s) > 1]
