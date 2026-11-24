import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import Layout from './components/Layout';
import Chat from './pages/Chat';
import Cases from './pages/Cases';
import Documents from './pages/Documents';
import Pipeline from './pages/Pipeline';
import Dashboard from './pages/Dashboard';
import { CaseProvider } from './services/CaseContext';
import './index.css';

function App() {
  return (
    <CaseProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            {/* 1. Chat on top */}
            <Route path="/" element={<Chat />} />
            {/* 2. Cases matter */}
            <Route path="/cases" element={<Cases />} />
            {/* 3. Documents & Laws Library */}
            <Route path="/documents" element={<Documents />} />
            {/* 4. Pipeline */}
            <Route path="/pipeline" element={<Pipeline />} />
            {/* 5. Dashboard */}
            <Route path="/dashboard" element={<Dashboard />} />
            {/* Fallback */}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </CaseProvider>
  );
}

export default App;
