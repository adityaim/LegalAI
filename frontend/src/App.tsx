import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import Layout from './components/Layout';
import Chat from './pages/Chat';
import Cases from './pages/Cases';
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
            {/* 3. Pipeline on 3rd */}
            <Route path="/pipeline" element={<Pipeline />} />
            {/* 4. Dashboard on 4th */}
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
