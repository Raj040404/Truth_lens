import React, { useMemo } from 'react';
import { ArrowLeft, ShieldCheck, Activity, Brain, Globe, ExternalLink, Scale, GitMerge, AlertTriangle } from 'lucide-react';
import {
    Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer,
    BarChart, Bar, XAxis, Tooltip, Cell, PieChart, Pie
} from 'recharts';

export default function EvidencePage({ data, onBack }) {
    if (!data || !data.analytics) return null;

    const { analytics, evidence, graph_data, debate, entropy_analysis } = data;
    const sentimentData = analytics.sentiment_analysis;
    const biasData = analytics.source_bias;

    // --- 1. Graph Visualization Logic ---
    // Simple force-directed-like layout calculation for prototype (SVG based)
    const GraphVisualizer = useMemo(() => {
        if (!graph_data || !graph_data.nodes || graph_data.nodes.length === 0) {
            return (
                <div className="flex items-center justify-center h-64 border border-dashed border-zinc-800 rounded-xl text-zinc-500">
                    No Graph Path Data Available for this Claim
                </div>
            );
        }

        // Arrange nodes in a circle for simplicity in this version
        const nodes = graph_data.nodes;
        const edges = graph_data.links || graph_data.edges || [];
        const centerX = 300;
        const centerY = 200;
        const radius = 150;

        const positions = nodes.reduce((acc, node, idx) => {
            if (node.id === "CLAIM") {
                acc[node.id] = { x: centerX, y: centerY };
            } else {
                const angle = (idx / (nodes.length - 1)) * 2 * Math.PI;
                acc[node.id] = {
                    x: centerX + radius * Math.cos(angle),
                    y: centerY + radius * Math.sin(angle)
                };
            }
            return acc;
        }, {});

        return (
            <svg width="100%" height="400" viewBox="0 0 600 400" className="bg-zinc-950 rounded-xl border border-zinc-800">
                <defs>
                    <marker id="arrowhead" markerWidth="10" markerHeight="7" refX="28" refY="3.5" orient="auto">
                        <polygon points="0 0, 10 3.5, 0 7" fill="#52525b" />
                    </marker>
                </defs>
                {/* Lines */}
                {edges.map((link, i) => {
                    const start = positions[link.source];
                    const end = positions[link.target];
                    if (!start || !end) return null;
                    return (
                        <g key={i}>
                            <line
                                x1={start.x} y1={start.y}
                                x2={end.x} y2={end.y}
                                stroke={link.color === 'green' ? '#22c55e' : link.color === 'red' ? '#ef4444' : '#52525b'}
                                strokeWidth="2"
                                markerEnd="url(#arrowhead)"
                            />
                        </g>
                    );
                })}
                {/* Nodes */}
                {nodes.map((node) => {
                    const pos = positions[node.id];
                    return (
                        <g key={node.id}>
                            <circle
                                cx={pos.x} cy={pos.y}
                                r={node.type === 'claim' ? 30 : 20}
                                fill={node.type === 'claim' ? '#8b5cf6' : '#27272a'}
                                stroke={node.type === 'claim' ? '#a78bfa' : '#52525b'}
                                strokeWidth="2"
                            />
                            <text x={pos.x} y={pos.y + 5} textAnchor="middle" fill="white" fontSize="10" fontWeight="bold">
                                {node.label.length > 10 ? node.label.substring(0, 8) + '..' : node.label}
                            </text>
                        </g>
                    );
                })}
            </svg>
        );
    }, [graph_data]);

    return (
        <div className="min-h-screen bg-zinc-950 text-zinc-100 p-8 font-sans animate-in fade-in duration-500">
            <div className="max-w-7xl mx-auto">

                {/* Header Navigation */}
                <button
                    onClick={onBack}
                    className="flex items-center gap-2 text-zinc-400 hover:text-white mb-8 transition-colors group"
                >
                    <div className="p-2 rounded-full bg-zinc-900 group-hover:bg-zinc-800 transition-colors">
                        <ArrowLeft size={20} />
                    </div>
                    <span className="font-semibold tracking-wide">Back to Dashboard</span>
                </button>

                <header className="mb-12">
                    <h1 className="text-5xl font-black mb-4 bg-gradient-to-r from-blue-400 to-violet-400 bg-clip-text text-transparent">
                        Neuro-Symbolic Verification
                    </h1>
                    <p className="text-xl text-zinc-500 max-w-2xl">
                        Graph-guided reasoning graph, adversarial debate, and entropy analysis.
                    </p>
                </header>

                <div className="grid grid-cols-1 gap-12">

                    {/* TOP SECTION: KNOWLEDGE GRAPH & ENTROPY */}
                    <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
                        {/* Knowledge Graph */}
                        <div className="lg:col-span-2 bg-zinc-900/50 border border-zinc-800 rounded-3xl p-8">
                            <div className="flex items-center justify-between mb-6">
                                <div className="flex items-center gap-3">
                                    <GitMerge className="text-violet-400" size={24} />
                                    <h3 className="text-xl font-bold">Reasoning Graph</h3>
                                </div>
                                <span className="text-xs text-zinc-500 uppercase tracking-widest border border-zinc-700 px-2 py-1 rounded">Live Logic Path</span>
                            </div>
                            {GraphVisualizer}
                        </div>

                        {/* Semantic Entropy Gauge */}
                        <div className="bg-zinc-900/50 border border-zinc-800 rounded-3xl p-8 relative overflow-hidden">
                            <div className="flex items-center gap-3 mb-6">
                                <Activity className="text-blue-400" size={24} />
                                <h3 className="text-xl font-bold">Semantic Entropy</h3>
                            </div>
                            <div className="relative h-64 flex items-center justify-center">
                                <ResponsiveContainer width="100%" height="100%">
                                    <PieChart>
                                        <Pie
                                            data={[{ value: analytics.trust_score }, { value: 100 - analytics.trust_score }]}
                                            innerRadius={60}
                                            outerRadius={80}
                                            startAngle={180}
                                            endAngle={0}
                                            dataKey="value"
                                        >
                                            <Cell fill={analytics.trust_score > 80 ? "#22c55e" : analytics.trust_score > 50 ? "#eab308" : "#ef4444"} />
                                            <Cell fill="#27272a" />
                                        </Pie>
                                    </PieChart>
                                </ResponsiveContainer>
                                <div className="absolute text-center mt-10">
                                    <span className={`text-5xl font-black ${analytics.trust_score > 80 ? "text-green-500" : analytics.trust_score > 50 ? "text-yellow-500" : "text-red-500"}`}>
                                        {analytics.trust_score}%
                                    </span>
                                    <p className="text-zinc-500 text-sm font-semibold uppercase tracking-wider mt-1">Confidence</p>
                                </div>
                            </div>
                            <div className="mt-4 p-4 bg-zinc-950 rounded-xl border border-zinc-800 text-sm text-zinc-400">
                                {entropy_analysis ? entropy_analysis.rationale : "Analysis pending..."}
                            </div>
                        </div>
                    </div>

                    {/* MIDDLE SECTION: ADVERSARIAL DEBATE */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                        {/* Prosecutor */}
                        <div className="bg-red-950/20 border border-red-900/50 rounded-3xl p-8">
                            <div className="flex items-center gap-3 mb-6 text-red-400">
                                <AlertTriangle size={24} />
                                <h3 className="text-xl font-bold">Prosecutor Agent</h3>
                            </div>
                            <ul className="space-y-4">
                                {debate?.prosecutor?.map((arg, idx) => (
                                    <li key={idx} className="flex gap-3 text-red-100/80 leading-relaxed">
                                        <span className="font-mono text-red-500/50">0{idx + 1}</span>
                                        {arg}
                                    </li>
                                ))}
                            </ul>
                        </div>

                        {/* Defender */}
                        <div className="bg-emerald-950/20 border border-emerald-900/50 rounded-3xl p-8">
                            <div className="flex items-center gap-3 mb-6 text-emerald-400">
                                <ShieldCheck size={24} />
                                <h3 className="text-xl font-bold">Defender Agent</h3>
                            </div>
                            <ul className="space-y-4">
                                {debate?.defender?.map((arg, idx) => (
                                    <li key={idx} className="flex gap-3 text-emerald-100/80 leading-relaxed">
                                        <span className="font-mono text-emerald-500/50">0{idx + 1}</span>
                                        {arg}
                                    </li>
                                ))}
                            </ul>
                        </div>
                    </div>

                    {/* BOTTOM SECTION: ANALYTICS (Charts) */}
                    <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
                        <div className="lg:col-span-1 bg-zinc-900/50 border border-zinc-800 rounded-3xl p-8">
                            <h3 className="text-lg font-bold mb-6 text-zinc-400">Contextual Bias</h3>
                            <div className="h-64">
                                <ResponsiveContainer width="100%" height="100%">
                                    {biasData ? (
                                        <RadarChart cx="50%" cy="50%" outerRadius="80%" data={biasData}>
                                            <PolarGrid stroke="#3f3f46" />
                                            <PolarAngleAxis dataKey="subject" tick={{ fill: '#a1a1aa', fontSize: 12 }} />
                                            <PolarRadiusAxis angle={30} domain={[0, 150]} tick={false} axisLine={false} />
                                            <Radar name="Bias" dataKey="A" stroke="#8b5cf6" fill="#8b5cf6" fillOpacity={0.3} />
                                        </RadarChart>
                                    ) : (
                                        <div className="flex items-center justify-center h-full text-zinc-600">No Bias Data</div>
                                    )}
                                </ResponsiveContainer>
                            </div>
                        </div>

                        <div className="lg:col-span-2 bg-zinc-900/50 border border-zinc-800 rounded-3xl p-8">
                            <h3 className="text-lg font-bold mb-6 text-zinc-400">Verified Sources</h3>
                            <div className="grid grid-cols-1 gap-4">
                                {evidence.map((source, idx) => (
                                    <a
                                        key={idx}
                                        href={source.url}
                                        target="_blank"
                                        rel="noreferrer"
                                        className="flex items-center justify-between p-4 rounded-xl bg-zinc-950 border border-zinc-800 hover:border-blue-500/50 transition-all group"
                                    >
                                        <div className="flex items-center gap-4">
                                            <div className="w-10 h-10 rounded-full bg-zinc-800 flex items-center justify-center text-zinc-400 font-bold text-sm">
                                                {idx + 1}
                                            </div>
                                            <div>
                                                <h4 className="font-bold text-zinc-200 group-hover:text-blue-400 transition-colors">
                                                    {source.name}
                                                </h4>
                                                <p className="text-xs text-zinc-500 truncate max-w-md">{source.snippet || source.url}</p>
                                            </div>
                                        </div>
                                        <ExternalLink size={18} className="text-zinc-600 group-hover:text-blue-400" />
                                    </a>
                                ))}
                            </div>
                        </div>
                    </div>

                </div>
            </div>
        </div>
    );
}
