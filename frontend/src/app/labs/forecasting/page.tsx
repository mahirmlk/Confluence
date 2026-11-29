import ForecastLab from "./ForecastLab";

export const metadata = {
  title: "Forecasting Baselines | Confluence",
  description: "Compare simple local forecasts with a chronological synthetic holdout.",
};

export default function ForecastingPage() {
  return <ForecastLab />;
}
