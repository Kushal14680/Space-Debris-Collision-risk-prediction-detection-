import React, { useState, useEffect, useCallback, useRef } from 'react';
import './App.css';
import { OrbitCanvas } from './components/OrbitCanvas';
import { DebrisManager } from './components/DebrisManager';
import { RiskPanel } from './components/RiskPanel';
import { RiskEngineClient } from './api';

function App() {
  const [mode, setMode] = useState('free');
  const [modelType, setModelType] = useState('Hybrid LightGBM');
  const [debrisList, setDebrisList] = useState([]);
  const [riskData, setRiskData] = useState({ risk_score: 0, classification: 'low', closest_distance: 9999 });
  const [maneuverActive, setManeuverActive] = useState(false);
  const [maneuverCount, setManeuverCount] = useState(0);
  const [eventMsg, setEventMsg] = useState({ text: 'System ready — drag debris from the tray onto the orbital map.', type: 'ev-info' });
  const [scores, setScores] = useState({ placed: 0, detected: 0, dodged: 0 });

  // Use refs for debouncing
  const debounceRef = useRef(null);
  const latestSatPosRef = useRef({x: 0, y: 0});

  const fetchRisk = async (satPos, debris) => {
    if (debris.length === 0) {
      setRiskData({ risk_score: 0, classification: 'low', closest_distance: 9999 });
      return;
    }
    const result = await RiskEngineClient.predictRisk(satPos, debris, modelType);
    setRiskData(result);

    if (result.classification === 'high') {
      setEventMsg({ text: 'ALERT: High collision risk detected! Autopilot engaging...', type: 'ev-danger' });
      if (mode === 'challenge') {
        setScores(s => ({ ...s, detected: s.detected + 1 }));
      }
    } else if (result.classification === 'medium') {
      setEventMsg({ text: 'Warning: Debris proximity elevated. Monitoring trajectory.', type: 'ev-warn' });
    }
  };

  const handleSimulationTick = useCallback((satPos) => {
    latestSatPosRef.current = satPos;
    // We already throttle this to twice a second in OrbitCanvas.
    // Calling fetchRisk here allows the "real" ML model to evaluate risk based on current distance,
    // without the UI lag caused by a colliding debounce timer.
    if (debrisList.length > 0 && !maneuverActive) {
      fetchRisk(satPos, debrisList);
    }
  }, [debrisList, maneuverActive, modelType]);

  const handleDebrisAdded = useCallback((debris) => {
    setDebrisList(prev => {
      const newList = [...prev, debris];
      fetchRisk(latestSatPosRef.current, newList);
      return newList;
    });

    if (mode === 'challenge') {
      setScores(s => ({ ...s, placed: s.placed + 1 }));
    }
    setEventMsg({ text: 'Debris placed. Analyzing trajectory...', type: 'ev-info' });
  }, [mode]);

  useEffect(() => {
    if (riskData.classification === 'high') {
      if (!maneuverActive) {
        setManeuverActive(true);
        setManeuverCount(c => c + 1);
        setEventMsg({ text: 'AUTOPILOT: High risk detected. Active orbital deflection engaged.', type: 'ev-warn' });
        if (mode === 'challenge') setScores(s => ({ ...s, dodged: s.dodged + 1 }));
      }
    } else {
      if (maneuverActive) {
        setManeuverActive(false);
        setEventMsg({ text: 'Threat cleared. Returning to nominal orbit.', type: 'ev-ok' });
      }
    }
  }, [riskData.classification, maneuverActive, mode]);

  const clearDebris = () => {
    setDebrisList([]);
    setRiskData({ risk_score: 0, classification: 'low', closest_distance: 9999 });
    setEventMsg({ text: 'Debris cleared. Orbit nominal.', type: 'ev-ok' });
  };

  const resetAll = () => {
    setDebrisList([]);
    setManeuverActive(false);
    setManeuverCount(0);
    setScores({ placed: 0, detected: 0, dodged: 0 });
    setRiskData({ risk_score: 0, classification: 'low', closest_distance: 9999 });
    setEventMsg({ text: 'System reset. Ready for new scenario.', type: 'ev-info' });
  };

  const handleModeChange = (m) => {
    setMode(m);
    resetAll();
    if (m === 'challenge') {
      setEventMsg({ text: 'Beat the AI: place debris to trigger a collision before the satellite dodges!', type: 'ev-warn' });
    } else {
      setEventMsg({ text: 'Free play: drag debris anywhere and watch the model react.', type: 'ev-info' });
    }
  };

  return (
    <div className="app-container">
      <div className="header">
        <div className="title-block">
          <h2>Place & Predict</h2>
          <p>Drag debris onto the orbital map — watch the AI react</p>
        </div>
        <div style={{display: 'flex', gap: '12px', alignItems: 'center'}}>
          <select 
            className="model-select"
            value={modelType}
            onChange={(e) => {
              setModelType(e.target.value);
              setEventMsg({ text: `Switched model to ${e.target.value}`, type: 'ev-info' });
              if (debrisList.length > 0) fetchRisk(latestSatPosRef.current, debrisList);
            }}
          >
            <option value="BiLSTM">BiLSTM (Ridge)</option>
            <option value="RF">RF (Tabular)</option>
            <option value="LightGBM">LightGBM (Tabular)</option>
            <option value="Hybrid RF">Hybrid RF</option>
            <option value="Hybrid LightGBM">Hybrid LightGBM</option>
            <option value="Stacking Meta-Model">Stacking Meta-Model</option>
          </select>
          <div className="mode-btns">
            <button 
              className={`mode-btn ${mode === 'free' ? 'active' : ''}`}
              onClick={() => handleModeChange('free')}
            >
              Free Play
            </button>
            <button 
              className={`mode-btn ${mode === 'challenge' ? 'active' : ''}`}
              onClick={() => handleModeChange('challenge')}
            >
              Beat the AI
            </button>
          </div>
        </div>
      </div>

      {mode === 'challenge' && (
        <div className="score-bar">
          <div className="score-item"><div className="score-val">{scores.placed}</div><div className="score-lbl">Debris placed</div></div>
          <div className="score-item"><div className="score-val">{scores.detected}</div><div className="score-lbl">Detected</div></div>
          <div className="score-item"><div className="score-val">{scores.dodged}</div><div className="score-lbl">Dodged</div></div>
          <div className="challenge-hint">Goal: place debris to trigger collision before the satellite dodges!</div>
        </div>
      )}

      <div className="arena-row">
        <OrbitCanvas 
          mode={mode}
          debrisList={debrisList}
          onDebrisAdded={handleDebrisAdded}
          riskScore={riskData.risk_score}
          maneuverActive={maneuverActive}
          onSimulationTick={handleSimulationTick}
        />

        <div className="side-panel">
          <RiskPanel 
            riskScore={riskData.risk_score}
            classification={riskData.classification}
            closestDistance={riskData.closest_distance}
            debrisCount={debrisList.length}
            maneuverCount={maneuverCount}
          />
          <DebrisManager usedDebrisIds={debrisList.map(d => d.id)} />
        </div>
      </div>

      <div className={`event-feed ${eventMsg.type}`}>
        {eventMsg.text}
      </div>

      <div className="bottom-row">
        <button className="action-btn" onClick={clearDebris}>Clear Debris</button>
        <button className="action-btn" onClick={resetAll}>Reset All</button>
      </div>
    </div>
  );
}

export default App;
