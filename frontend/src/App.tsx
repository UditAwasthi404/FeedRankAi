import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Layout from './components/Layout.tsx';
import DashboardPage from './pages/DashboardPage.tsx';
import SimulationPage from './pages/SimulationPage.tsx';
import TrainingPage from './pages/TrainingPage.tsx';
import ExperimentsPage from './pages/ExperimentsPage.tsx';
import RecommendationPage from './pages/RecommendationPage.tsx';
import EmbeddingsPage from './pages/EmbeddingsPage.tsx';
import ModelRegistryPage from './pages/ModelRegistryPage.tsx';

export default function App() {
  return (
    <Router>
      <Layout>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/simulation" element={<SimulationPage />} />
          <Route path="/training" element={<TrainingPage />} />
          <Route path="/experiments" element={<ExperimentsPage />} />
          <Route path="/recommendations" element={<RecommendationPage />} />
          <Route path="/embeddings" element={<EmbeddingsPage />} />
          <Route path="/registry" element={<ModelRegistryPage />} />
        </Routes>
      </Layout>
    </Router>
  );
}
