import { AnimatePresence, motion } from "framer-motion";
import type { ReactNode } from "react";
import { Route, Routes, useLocation } from "react-router-dom";
import { Layout } from "./components/Layout";
import { ComparisonPage } from "./pages/ComparisonPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DatasetManagerPage } from "./pages/DatasetManagerPage";
import { DeploymentRecommendationPage } from "./pages/DeploymentRecommendationPage";
import { ExperimentHistoryPage } from "./pages/ExperimentHistoryPage";
import { LiveTrainingPage } from "./pages/LiveTrainingPage";
import { NewExperimentPage } from "./pages/NewExperimentPage";
import { ResourceMonitorPage } from "./pages/ResourceMonitorPage";
import { ResultsPage } from "./pages/ResultsPage";
import { SettingsPage } from "./pages/SettingsPage";
import { SyntheticViewerPage } from "./pages/SyntheticViewerPage";

function PageTransition({ children }: { children: ReactNode }) {
  return (
    <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.22 }}>
      {children}
    </motion.div>
  );
}

export function App() {
  const location = useLocation();
  return (
    <AnimatePresence mode="wait">
      <Routes location={location} key={location.pathname}>
        <Route element={<Layout />}>
          <Route index element={<PageTransition><DashboardPage /></PageTransition>} />
          <Route path="datasets" element={<PageTransition><DatasetManagerPage /></PageTransition>} />
          <Route path="experiments/new" element={<PageTransition><NewExperimentPage /></PageTransition>} />
          <Route path="training" element={<PageTransition><LiveTrainingPage /></PageTransition>} />
          <Route path="results" element={<PageTransition><ResultsPage /></PageTransition>} />
          <Route path="synthetic" element={<PageTransition><SyntheticViewerPage /></PageTransition>} />
          <Route path="history" element={<PageTransition><ExperimentHistoryPage /></PageTransition>} />
          <Route path="compare" element={<PageTransition><ComparisonPage /></PageTransition>} />
          <Route path="resources" element={<PageTransition><ResourceMonitorPage /></PageTransition>} />
          <Route path="deployment" element={<PageTransition><DeploymentRecommendationPage /></PageTransition>} />
          <Route path="settings" element={<PageTransition><SettingsPage /></PageTransition>} />
        </Route>
      </Routes>
    </AnimatePresence>
  );
}
