import { useEffect, useRef } from 'react'

// Decorative background: a small particle swarm that moves with the PSO velocity rule
//   v = w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)
// toward a slowly wandering global best. Turned off for users who prefer reduced motion.
export default function SwarmBackground() {
  const ref = useRef(null)

  useEffect(() => {
    const canvas = ref.current
    const ctx = canvas.getContext('2d')
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let w = 0, h = 0, raf = 0, t = 0
    const dpr = Math.min(window.devicePixelRatio || 1, 2)

    const resize = () => {
      w = window.innerWidth; h = window.innerHeight
      canvas.width = w * dpr; canvas.height = h * dpr
      canvas.style.width = w + 'px'; canvas.style.height = h + 'px'
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    }
    resize()
    window.addEventListener('resize', resize)

    const N = Math.round(Math.min(70, Math.max(30, (w * h) / 26000)))
    const P = Array.from({ length: N }, () => {
      const x = Math.random() * w, y = Math.random() * h
      return { x, y, vx: (Math.random() - 0.5) * 2, vy: (Math.random() - 0.5) * 2, bx: x, by: y }
    })

    const draw = () => {
      t += 0.004
      // global best wanders along a Lissajous path
      const gx = w * (0.5 + 0.32 * Math.sin(t * 1.3))
      const gy = h * (0.45 + 0.28 * Math.sin(t * 0.9 + 1))
      ctx.clearRect(0, 0, w, h)

      for (const p of P) {
        const r1 = Math.random(), r2 = Math.random()
        p.vx = 0.96 * p.vx + 0.004 * r1 * (p.bx - p.x) + 0.006 * r2 * (gx - p.x)
        p.vy = 0.96 * p.vy + 0.004 * r1 * (p.by - p.y) + 0.006 * r2 * (gy - p.y)
        const sp = Math.hypot(p.vx, p.vy), max = 2.2
        if (sp > max) { p.vx *= max / sp; p.vy *= max / sp }
        p.x += p.vx; p.y += p.vy
        if (Math.random() < 0.004) { p.bx = Math.random() * w; p.by = Math.random() * h } // new personal best
      }

      // links between nearby particles
      for (let i = 0; i < P.length; i++) {
        for (let j = i + 1; j < P.length; j++) {
          const dx = P[i].x - P[j].x, dy = P[i].y - P[j].y, d = dx * dx + dy * dy
          if (d < 120 * 120) {
            ctx.strokeStyle = `rgba(94, 234, 212, ${0.12 * (1 - Math.sqrt(d) / 120)})`
            ctx.lineWidth = 1
            ctx.beginPath(); ctx.moveTo(P[i].x, P[i].y); ctx.lineTo(P[j].x, P[j].y); ctx.stroke()
          }
        }
      }
      for (const p of P) {
        ctx.fillStyle = 'rgba(165, 180, 252, 0.55)'
        ctx.beginPath(); ctx.arc(p.x, p.y, 1.6, 0, Math.PI * 2); ctx.fill()
      }
      // global best marker
      const g = ctx.createRadialGradient(gx, gy, 0, gx, gy, 60)
      g.addColorStop(0, 'rgba(34, 211, 238, 0.22)'); g.addColorStop(1, 'rgba(34, 211, 238, 0)')
      ctx.fillStyle = g; ctx.beginPath(); ctx.arc(gx, gy, 60, 0, Math.PI * 2); ctx.fill()

      if (!reduce) raf = requestAnimationFrame(draw)
    }
    draw()

    const onVis = () => {
      cancelAnimationFrame(raf)
      if (!document.hidden && !reduce) raf = requestAnimationFrame(draw)
    }
    document.addEventListener('visibilitychange', onVis)
    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('resize', resize)
      document.removeEventListener('visibilitychange', onVis)
    }
  }, [])

  return <canvas ref={ref} className="swarm-bg" aria-hidden="true" />
}
