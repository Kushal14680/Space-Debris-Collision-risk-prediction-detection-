import React from 'react';

const INITIAL_DEBRIS = [
  { id: 0, label: 'S', title: 'Small debris' },
  { id: 1, label: 'M', title: 'Medium debris' },
  { id: 2, label: 'L', title: 'Large debris' },
  { id: 3, label: 'μ', title: 'Micro debris' },
  { id: 4, label: 'S', title: 'Small debris' },
  { id: 5, label: 'M', title: 'Medium debris' },
  { id: 6, label: 'L', title: 'Large debris' },
  { id: 7, label: 'μ', title: 'Micro debris' }
];

export const DebrisManager = ({ usedDebrisIds }) => {
  const handleDragStart = (e, item) => {
    if (usedDebrisIds.includes(item.id)) {
      e.preventDefault();
      return;
    }
    e.dataTransfer.effectAllowed = 'copy';
    e.dataTransfer.setData("application/json", JSON.stringify(item));
  };

  return (
    <div className="panel-card">
      <div className="card-label">Debris tray — drag to place</div>
      <div className="debris-tray">
        {INITIAL_DEBRIS.map((item) => (
          <div
            key={item.id}
            className={`d-chip ${usedDebrisIds.includes(item.id) ? 'used' : ''}`}
            draggable={!usedDebrisIds.includes(item.id)}
            title={item.title}
            onDragStart={(e) => handleDragStart(e, item)}
          >
            {item.label}
          </div>
        ))}
      </div>
    </div>
  );
};
