const API_URL = 'http://localhost:8000';

export class RiskEngineClient {
  static async predictRisk(satellite, debrisList, modelType) {
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          satellite,
          debris: debrisList,
          model_type: modelType
        }),
      });
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      const data = await response.json();
      return data;
    } catch (error) {
      console.error("Risk prediction failed:", error);
      // Fallback
      return { risk_score: 0, classification: "low", closest_distance: -1 };
    }
  }
}
