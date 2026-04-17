import React, { useState } from 'react';
import { Activity, ShieldAlert, CheckCircle, Search, Upload, FileText, AlertTriangle } from 'lucide-react';
import axios from 'axios';

export default function AnalysisDashboard({ onViewEvidence, onViewSource }) {
    const [text, setText] = useState("");
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);

    const handleAnalyze = async () => {
        setLoading(true);
        const formData = new FormData();
        formData.append('text', text);

        try {
            const res = await axios.post('http://localhost:8000/api/analyze', formData);
            setResult(res.data);
        } catch (e) {
            alert("Error connecting to TruthLens Backend");
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="min-h-screen bg-zinc-950 text-zinc-100 font-sans p-8">
            <header className="max-w-5xl mx-auto mb-12 text-center">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-orange-500/10 text-orange-400 border border-orange-500/20 text-xs font-bold tracking-widest uppercase mb-4">
                    Custom Architecture v2.0
                </div>
                <h1 className="text-6xl font-black mb-4 tracking-tighter">
                    TruthLens <span className="text-blue-500">Engine</span>
                </h1>
                <p className="text-zinc-500 text-lg max-w-2xl mx-auto leading-relaxed">
                    A bespoke multimodal system fusing <span className="text-zinc-300 font-semibold">RoBERTa</span>, <span className="text-zinc-300 font-semibold">CLIP</span>, and <span className="text-zinc-300 font-semibold">LLM Verification</span> for high-stakes medical misinformation detection.
                </p>
            </header>

            <main className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-8">
                {/* Input Column */}
                <div className="space-y-6">
                    <div className="bg-zinc-900/50 backdrop-blur border border-zinc-800 rounded-2xl p-6 shadow-2xl">
                        <div className="flex items-center gap-3 mb-6">
                            <div className="w-10 h-10 rounded-full bg-blue-500/10 flex items-center justify-center text-blue-500">
                                <Search size={20} />
                            </div>
                            <h2 className="text-xl font-bold">Input Data</h2>
                        </div>

                        <textarea
                            className="w-full h-48 bg-zinc-950 border border-zinc-800 rounded-xl p-4 resize-none focus:ring-2 focus:ring-blue-500/50 outline-none transition-all placeholder:text-zinc-700"
                            placeholder="Enter social media text or medical claim..."
                            value={text}
                            onChange={(e) => setText(e.target.value)}
                        />

                        <div className="mt-4 border-2 border-dashed border-zinc-800 rounded-xl p-8 text-center text-zinc-600 hover:border-zinc-700 hover:bg-zinc-900/50 transition-all cursor-pointer">
                            <Upload className="mx-auto mb-2 opacity-50" />
                            <p className="text-sm font-medium">Drop Image Evidence (Optional)</p>
                        </div>

                        <button
                            onClick={handleAnalyze}
                            disabled={!text || loading}
                            className="w-full mt-6 bg-gradient-to-r from-blue-600 to-violet-600 py-4 rounded-xl font-bold hover:opacity-90 transition-opacity disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                            {loading ? "Running Neural Inference..." : "Analyze Veracity"}
                        </button>
                    </div>
                </div>

                {/* Output Column */}
                <div className="space-y-6">
                    {result ? (
                        <div className="animate-in fade-in slide-in-from-bottom-5 duration-500 space-y-6">
                            {/* Verdict Card */}
                            <div className="bg-zinc-900/80 border border-zinc-800 rounded-2xl p-8 relative overflow-hidden">
                                <div className={`absolute top-0 right-0 w-32 h-32 blur-3xl rounded-full opacity-20 ${result.label === 'Fake' ? 'bg-red-500' : 'bg-green-500'}`} />

                                <div className="relative z-10 flex justify-between items-start">
                                    <div>
                                        <p className="text-zinc-500 text-sm font-bold uppercase tracking-wider mb-1">System Verdict</p>
                                        <h2 className={`text-5xl font-black ${result.label === 'Fake' ? 'text-red-500' : 'text-green-500'}`}>
                                            {result.label.toUpperCase()}
                                        </h2>
                                    </div>
                                    {result.risk_level === 'Critical' && (
                                        <div className="bg-red-500/10 text-red-500 px-4 py-2 rounded-lg border border-red-500/20 flex items-center gap-2 font-bold animate-pulse">
                                            <AlertTriangle size={18} /> CRITICAL MEDICAL RISK
                                        </div>
                                    )}
                                </div>

                                <div className="mt-8 flex items-center gap-4">
                                    <div className="flex-1">
                                        <div className="flex justify-between text-sm mb-2 text-zinc-400">
                                            <span>Confidence</span>
                                            <span>{result.confidence * 100}%</span>
                                        </div>
                                        <div className="h-2 w-full bg-zinc-800 rounded-full overflow-hidden">
                                            <div className={`h-full ${result.label === 'Fake' ? 'bg-red-500' : 'bg-green-500'}`} style={{ width: `${result.confidence * 100}%` }} />
                                        </div>
                                    </div>

                                    <button
                                        onClick={() => onViewEvidence(result)}
                                        className="bg-zinc-800 hover:bg-zinc-700 text-zinc-300 hover:text-white px-6 py-3 rounded-xl font-bold transition-all flex items-center gap-2 border border-zinc-700"
                                    >
                                        <Activity size={18} />
                                        Deep Dive
                                    </button>
                                </div>
                            </div>

                            {/* Explanation */}
                            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
                                <div className="flex items-center gap-2 mb-4 text-blue-400 font-semibold">
                                    <Activity size={18} />
                                    <h3>LLM Reasoning Trace</h3>
                                </div>
                                <p className="text-zinc-300 leading-relaxed">
                                    {result.explanation.rationale}
                                </p>
                            </div>

                            {/* Evidence */}
                            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
                                <div className="flex items-center gap-2 mb-4 text-violet-400 font-semibold">
                                    <FileText size={18} />
                                    <h3>Retrieved Evidence</h3>
                                </div>
                                <div className="space-y-2">
                                    {result.evidence.map((ev, i) => (
                                        <div key={i} className="p-3 bg-zinc-950 rounded-lg border border-zinc-800/50 text-sm text-zinc-400 flex flex-col group hover:border-violet-500/30 transition-colors">
                                            <div className="flex justify-between items-start mb-2">
                                                <div className="flex gap-2">
                                                    <span className="font-mono text-violet-500/50 font-bold">#{i + 1}</span>
                                                    <span className="font-bold text-zinc-300">{ev.name}</span>
                                                </div>
                                                <button
                                                    onClick={() => onViewSource(ev)}
                                                    className="text-violet-500 group-hover:underline text-xs font-semibold uppercase tracking-wider shrink-0 ml-2"
                                                >
                                                    Deep Dive
                                                </button>
                                            </div>
                                            <p className="text-zinc-500 text-xs leading-relaxed pl-6 border-l-2 border-zinc-800 ml-1">
                                                <span className="text-zinc-600 font-semibold uppercase text-[10px] block mb-1">Extracted Fact:</span>
                                                {ev.snippet}
                                            </p>
                                        </div>
                                    ))}
                                </div>
                            </div>

                        </div>
                    ) : (
                        <div className="h-full flex flex-col items-center justify-center text-zinc-700 border-2 border-dashed border-zinc-900 rounded-2xl opacity-50">
                            <Activity size={64} className="mb-4" />
                            <p>Waiting for input...</p>
                        </div>
                    )}
                </div>
            </main>
        </div>
    );
}
