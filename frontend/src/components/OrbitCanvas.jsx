import React, { useRef, useEffect, useState, useCallback } from 'react';

const ORBIT_A = 160;
const ORBIT_B = 90;
const SAT_SPEED = 0.012;
const DEBRIS_SIZES = {S: 6, M: 10, L: 15, 'μ': 4};

export const OrbitCanvas = ({ 
  mode, 
  debrisList, 
  onDebrisAdded, 
  riskScore, 
  maneuverActive, 
  onSimulationTick 
}) => {
  const canvasRef = useRef(null);
  const reqRef = useRef(null);
  
  // Simulation state kept in refs to avoid re-triggering effect
  const stateRef = useRef({
    satAngle: 0,
    frame: 0,
    maneuverProgress: 0,
    deflectionIntensity: 0,
    collisionFlash: 0,
    dodgeFlash: 0,
    trailPoints: [],
    satX: 0,
    satY: 0
  });

  const orbitTilt = useCallback((a, intensity = 0) => {
    const CX = 460 / 2;
    const CY = 380 / 2;
    let px = CX + ORBIT_A * Math.cos(a);
    let py = CY + ORBIT_B * Math.sin(a) + 12 * Math.sin(a * 0.5);

    if (intensity > 0) {
      let maxDeflection = 0;
      for (const d of debrisList) {
        const dx = d.x - CX;
        const dy = d.y - CY;
        const d_angle = Math.atan2(dy, dx);
        
        let angleDiff = Math.abs(a - d_angle);
        if (angleDiff > Math.PI) angleDiff = 2 * Math.PI - angleDiff;
        
        // Nominal orbit radius at the debris angle
        const nom_px = CX + ORBIT_A * Math.cos(d_angle);
        const nom_py = CY + ORBIT_B * Math.sin(d_angle) + 12 * Math.sin(d_angle * 0.5);
        const R_o = Math.sqrt((nom_px - CX)**2 + (nom_py - CY)**2);
        const R_d = Math.sqrt(dx*dx + dy*dy);
        
        // If debris is threateningly close to the nominal trajectory zone
        if (Math.abs(R_d - R_o) < 90) {
          // Dynamic clearance: always stay at least 45px radially outward from the debris!
          const neededDeflection = Math.max(0, R_d - R_o + 45);
          
          // Fuel-efficient smooth maneuver: wide Gaussian curve instead of jagged bumps
          const bump = Math.exp(-(angleDiff * angleDiff) / 0.8);
          const localDeflection = neededDeflection * bump;
          
          if (localDeflection > maxDeflection) maxDeflection = localDeflection;
        }
      }
      
      if (maxDeflection > 0) {
        const finalDeflection = maxDeflection * intensity;
        const earthDx = px - CX;
        const earthDy = py - CY;
        const earthDist = Math.sqrt(earthDx*earthDx + earthDy*earthDy);
        
        // Deflect radially OUTWARDS by the required clearance
        px += (earthDx / earthDist) * finalDeflection; 
        py += (earthDy / earthDist) * finalDeflection;
      }
    }
    return { x: px, y: py };
  }, [debrisList]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const CX = W / 2, CY = H / 2;

    const s = stateRef.current;

    // Background
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#050a14';
    ctx.fillRect(0, 0, W, H);

    // Stars
    for (let i = 0; i < 180; i++) {
      const sx = (Math.sin(i * 127.3) * 0.5 + 0.5) * W;
      const sy = (Math.sin(i * 311.7) * 0.5 + 0.5) * H;
      ctx.globalAlpha = 0.2 + Math.sin(s.frame * 0.02 + i) * 0.1;
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(sx, sy, 0.6, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Earth
    const earthR = 52;
    const eg = ctx.createRadialGradient(CX - 10, CY - 10, 8, CX, CY, earthR);
    eg.addColorStop(0, '#1a4a7a');
    eg.addColorStop(0.5, '#0d2e56');
    eg.addColorStop(1, '#061424');
    ctx.beginPath();
    ctx.arc(CX, CY, earthR, 0, Math.PI * 2);
    ctx.fillStyle = eg;
    ctx.fill();
    ctx.strokeStyle = 'rgba(0,150,220,.35)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Orbit paths
    ctx.beginPath();
    for (let a = 0; a <= Math.PI * 2; a += 0.04) {
      const p = orbitTilt(a, 0); // Nominal orbit (dashed)
      a === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y);
    }
    ctx.strokeStyle = 'rgba(0,180,220,.15)';
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    ctx.stroke();
    ctx.setLineDash([]);

    if (s.deflectionIntensity > 0) {
      ctx.beginPath();
      for (let a = 0; a <= Math.PI * 2; a += 0.04) {
        const p = orbitTilt(a, s.deflectionIntensity);
        a === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y);
      }
      ctx.strokeStyle = `rgba(0,220,120,${0.3 * s.deflectionIntensity})`;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Trail
    if (s.trailPoints.length > 1) {
      for (let i = 1; i < s.trailPoints.length; i++) {
        const alpha = (i / s.trailPoints.length) * 0.4;
        ctx.globalAlpha = alpha;
        ctx.beginPath();
        ctx.moveTo(s.trailPoints[i-1].x, s.trailPoints[i-1].y);
        ctx.lineTo(s.trailPoints[i].x, s.trailPoints[i].y);
        ctx.strokeStyle = maneuverActive ? '#00e87a' : '#00c8f0';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // Debris
    for (const d of debrisList) {
      const sz = DEBRIS_SIZES[d.label] || 6;
      
      // Calculate closest distance to the nominal orbit for visual rendering
      let min_dist = Infinity;
      for (let a = 0; a <= Math.PI * 2; a += 0.04) {
        const p = orbitTilt(a, 0);
        const distToOrbit = Math.sqrt((p.x - d.x)**2 + (p.y - d.y)**2);
        if (distToOrbit < min_dist) min_dist = distToOrbit;
      }
      
      const danger = min_dist < 70 && riskScore >= 0.65;

      if (danger) {
        const gr = ctx.createRadialGradient(d.x, d.y, 0, d.x, d.y, 40);
        gr.addColorStop(0, 'rgba(255,60,60,.2)');
        gr.addColorStop(1, 'rgba(255,60,60,0)');
        ctx.beginPath(); ctx.arc(d.x, d.y, 40, 0, Math.PI * 2);
        ctx.fillStyle = gr; ctx.fill();
      }

      ctx.beginPath();
      ctx.arc(d.x, d.y, sz, 0, Math.PI * 2);
      ctx.fillStyle = danger ? '#ff4444' : '#f5a623';
      ctx.fill();
      ctx.strokeStyle = danger ? 'rgba(255,100,100,.5)' : 'rgba(245,166,35,.4)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = '#ffffff';
      ctx.font = `bold ${sz < 7 ? 7 : 9}px sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(d.label, d.x, d.y);
    }

    // Satellite Pos
    const curP = orbitTilt(s.satAngle, s.deflectionIntensity);
    s.satX = curP.x; 
    s.satY = curP.y;

    if (riskScore >= 0.65 && !maneuverActive) s.collisionFlash = Math.max(s.collisionFlash, 2);

    if (s.collisionFlash > 0) {
      ctx.beginPath();
      ctx.arc(s.satX, s.satY, 28 + s.collisionFlash * 4, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(255,60,60,${s.collisionFlash * 0.15})`;
      ctx.lineWidth = 2;
      ctx.stroke();
      s.collisionFlash = Math.max(0, s.collisionFlash - 0.04);
    }

    if (s.dodgeFlash > 0) {
      ctx.beginPath();
      ctx.arc(s.satX, s.satY, 24 + s.dodgeFlash * 3, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(0,232,120,${s.dodgeFlash * 0.2})`;
      ctx.lineWidth = 2;
      ctx.stroke();
      s.dodgeFlash = Math.max(0, s.dodgeFlash - 0.05);
    }

    // Draw Sat
    ctx.save();
    ctx.translate(s.satX, s.satY);
    ctx.rotate(s.satAngle + Math.PI / 2);

    ctx.fillStyle = '#00c8f0';
    ctx.fillRect(-6, -3, 12, 6);

    ctx.fillStyle = '#0d2e56';
    ctx.strokeStyle = '#00c8f0';
    ctx.lineWidth = 0.8;
    ctx.fillRect(-14, -2, 8, 4);
    ctx.strokeRect(-14, -2, 8, 4);
    ctx.fillRect(6, -2, 8, 4);
    ctx.strokeRect(6, -2, 8, 4);

    ctx.fillStyle = 'rgba(0,200,240,.5)';
    ctx.beginPath();
    ctx.arc(0, 0, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    const glowPulse = 0.15 + 0.1 * Math.sin(s.frame * 0.1);
    ctx.beginPath();
    ctx.arc(s.satX, s.satY, 12, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(0,200,240,${glowPulse})`;
    ctx.lineWidth = 1;
    ctx.stroke();

    if (riskScore >= 0.65) {
      ctx.fillStyle = `rgba(255,60,60,${0.6 + 0.3 * Math.sin(s.frame * 0.15)})`;
      ctx.font = '11px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('⚠ COLLISION RISK', CX, 22);
    }

    // Update state
    s.frame++;
    s.satAngle += SAT_SPEED;
    if (s.satAngle > Math.PI * 2) s.satAngle -= Math.PI * 2;

    // Smooth intensity interpolation (slowed down for better visual flow)
    if (maneuverActive) {
      s.deflectionIntensity = Math.min(1, s.deflectionIntensity + 0.01);
    } else {
      s.deflectionIntensity = Math.max(0, s.deflectionIntensity - 0.01);
    }

    s.trailPoints.push({x: s.satX, y: s.satY});
    if (s.trailPoints.length > 28) s.trailPoints.shift();

    if (s.frame % 30 === 0 && onSimulationTick) {
      onSimulationTick({ x: s.satX, y: s.satY });
    }

    reqRef.current = requestAnimationFrame(draw);
  }, [debrisList, riskScore, maneuverActive, orbitTilt, onSimulationTick]);

  useEffect(() => {
    reqRef.current = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(reqRef.current);
  }, [draw]);

  const handleDrop = (e) => {
    e.preventDefault();
    const data = e.dataTransfer.getData("application/json");
    if (!data) return;
    const { id, label } = JSON.parse(data);
    
    const rect = canvasRef.current.getBoundingClientRect();
    const x = (e.clientX - rect.left) * (canvasRef.current.width / rect.width);
    const y = (e.clientY - rect.top) * (canvasRef.current.height / rect.height);
    
    onDebrisAdded({ x, y, label, id });
  };

  const handleClick = (e) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const W = canvasRef.current.width;
    const H = canvasRef.current.height;
    const x = (e.clientX - rect.left) * (W / rect.width);
    const y = (e.clientY - rect.top) * (H / rect.height);
    const distFromCenter = Math.sqrt((x - W/2)**2 + (y - H/2)**2);
    if (distFromCenter < 55) return;

    onDebrisAdded({ x, y, label: 'S', id: Date.now() });
  };

  return (
    <div className="canvas-wrap" onDragOver={(e) => e.preventDefault()} onDrop={handleDrop}>
      <canvas 
        ref={canvasRef} 
        width={460} 
        height={380} 
        onClick={handleClick}
        className="game-canvas"
      />
    </div>
  );
};
