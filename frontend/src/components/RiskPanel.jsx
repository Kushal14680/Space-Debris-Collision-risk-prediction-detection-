import React from 'react';

export const RiskPanel = ({ riskScore, classification, closestDistance, debrisCount, maneuverCount }) => {
  const scorePercent = Math.round(riskScore * 100);
  
  let riskColor = 'var(--color-text-success)';
  let riskLabelText = 'Safe';
  let anomalyText = 'Low→Low';
  let insightText = 'No debris detected. Orbit nominal.';

  if (classification === 'high') {
    riskColor = 'var(--color-text-danger)';
    riskLabelText = 'HIGH RISK';
    anomalyText = 'Low→High';
    insightText = 'CRITICAL: Collision imminent. Avoidance maneuver recommended.';
  } else if (classification === 'medium') {
    riskColor = 'var(--color-text-warning)';
    riskLabelText = 'MEDIUM RISK';
    anomalyText = 'High→High';
    insightText = 'Elevated proximity detected. Monitoring trajectory.';
  } else if (debrisCount > 0) {
    riskLabelText = 'LOW RISK';
    insightText = 'Debris in vicinity. Low collision probability.';
  }

  const meters = Math.round(closestDistance * 6.25);
  const distClass = meters < 400 ? 'danger' : meters < 1000 ? 'warn' : 'ok';
  const distDisplay = closestDistance >= 9999 ? '—' : `${meters} m`;

  return (
    <>
      <div className="panel-card">
        <div className="card-label">Collision Risk</div>
        <div className="risk-pct" style={{ color: riskColor }}>{scorePercent}%</div>
        <div className="risk-label" style={{ color: riskColor }}>{riskLabelText}</div>
        <div className="risk-bar-bg">
          <div className="risk-bar" style={{ width: `${scorePercent}%`, background: riskColor }}></div>
        </div>
      </div>

      <div className="panel-card">
        <div className="card-label">Stats</div>
        <div className="stat-row">
          <span className="stat-k">Debris placed</span>
          <span className="stat-v">{debrisCount}</span>
        </div>
        <div className="stat-row">
          <span className="stat-k">Closest (m)</span>
          <span className={`stat-v ${distClass}`}>{distDisplay}</span>
        </div>
        <div className="stat-row">
          <span className="stat-k">Sat velocity</span>
          <span className="stat-v">7.8 km/s</span>
        </div>
        <div className="stat-row">
          <span className="stat-k">Anomaly</span>
          <span className={`stat-v ${classification === 'high' ? 'danger' : classification === 'medium' ? 'warn' : 'ok'}`}>
            {anomalyText}
          </span>
        </div>
        <div className="stat-row">
          <span className="stat-k">Maneuvers</span>
          <span className="stat-v">{maneuverCount}</span>
        </div>
      </div>

      <div className="panel-card">
        <div className="card-label">AI Insight</div>
        <div className="ai-insight">
          {insightText}
        </div>
      </div>
    </>
  );
};
