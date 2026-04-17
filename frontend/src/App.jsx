import React, { useState } from 'react';
import AnalysisDashboard from './components/Dashboard';
import EvidencePage from './components/EvidencePage';
import SourcePage from './components/SourcePage';

function App() {
    const [view, setView] = useState('dashboard'); // 'dashboard' | 'evidence' | 'source'
    const [evidenceData, setEvidenceData] = useState(null);
    const [selectedSource, setSelectedSource] = useState(null);

    const handleViewEvidence = (data) => {
        setEvidenceData(data);
        setView('evidence');
    };

    const handleViewSource = (source) => {
        setSelectedSource(source);
        setView('source');
    };

    const handleBack = () => {
        setView('dashboard');
    };

    return (
        <>
            <div style={{ display: view === 'dashboard' ? 'block' : 'none' }}>
                <AnalysisDashboard
                    onViewEvidence={handleViewEvidence}
                    onViewSource={handleViewSource}
                />
            </div>

            {view === 'evidence' && (
                <EvidencePage data={evidenceData} onBack={handleBack} />
            )}

            {view === 'source' && (
                <SourcePage source={selectedSource} onBack={handleBack} />
            )}
        </>
    );
}

export default App
