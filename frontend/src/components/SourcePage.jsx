import React from 'react';
import { ArrowLeft, Globe, Shield, Scale, Clock, CheckCircle2, XCircle, ExternalLink } from 'lucide-react';
import {
    BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell,
    AreaChart, Area, CartesianGrid
} from 'recharts';

export default function SourcePage({ source, onBack }) {
    if (!source) return null;

    // Mock Source Data (In real app, fetch this based on source.url)
    const sourceStats = {
        authority: Math.floor(Math.random() * (100 - 60) + 60), // Mock Domain Authority
        bias: Math.random() > 0.5 ? "Center-Left" : "Center-Right",
        founded: 1990 + Math.floor(Math.random() * 30),
        checks_passed: Math.floor(Math.random() * 50) + 50,
        checks_failed: Math.floor(Math.random() * 10),
    };

    const historyData = [
        { year: '2020', reliability: 85 },
        { year: '2021', reliability: 88 },
        { year: '2022', reliability: 82 },
        { year: '2023', reliability: 91 },
        { year: '2024', reliability: 89 },
    ];

    return (
        <div className="min-h-screen bg-zinc-950 text-zinc-100 p-8 font-sans animate-in zoom-in-95 duration-500">
            <div className="max-w-6xl mx-auto">

                {/* Nav */}
                <button
                    onClick={onBack}
                    className="flex items-center gap-2 text-zinc-500 hover:text-white mb-8 transition-colors group"
                >
                    <ArrowLeft size={20} className="group-hover:-translate-x-1 transition-transform" />
                    <span className="font-semibold">Back to Dashboard</span>
                </button>

                {/* Header */}
                <header className="flex items-start justify-between mb-12 border-b border-zinc-800 pb-8">
                    <div>
                        <div className="flex items-center gap-3 mb-2">
                            <Globe className="text-violet-500" size={32} />
                            <h1 className="text-4xl font-black tracking-tight">{source.name}</h1>
                        </div>
                        <p className="text-zinc-500 font-mono text-sm">{source.url}</p>
                    </div>
                    <div className="flex items-center gap-4">
                        <div className="px-4 py-2 bg-zinc-900 rounded-lg border border-zinc-800 text-center">
                            <p className="text-xs text-zinc-500 uppercase font-bold tracking-wider">Founded</p>
                            <p className="text-xl font-bold">{sourceStats.founded}</p>
                        </div>
                        <div className="px-4 py-2 bg-zinc-900 rounded-lg border border-zinc-800 text-center">
                            <p className="text-xs text-zinc-500 uppercase font-bold tracking-wider">Region</p>
                            <p className="text-xl font-bold">Global</p>
                        </div>
                    </div>
                </header>

                <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">

                    {/* Left: Domain Profile */}
                    <div className="lg:col-span-1 space-y-6">

                        {/* Bias Card */}
                        <div className="bg-zinc-900/30 border border-zinc-800 rounded-2xl p-6">
                            <div className="flex items-center gap-2 mb-4 text-orange-400">
                                <Scale size={20} />
                                <h3 className="font-bold text-lg">Editorial Bias</h3>
                            </div>
                            <div className="relative h-4 bg-zinc-800 rounded-full overflow-hidden mb-2">
                                <div className="absolute left-1/2 top-0 bottom-0 w-1 bg-white/20 z-10" /> {/* Center Marker */}
                                <div
                                    className={`absolute top-0 bottom-0 w-1/3 rounded-full opacity-60 ${sourceStats.bias.includes('Left') ? 'left-0 bg-blue-500' : 'right-0 bg-red-500'}`}
                                />
                            </div>
                            <div className="flex justify-between text-xs text-zinc-500 font-medium">
                                <span>Left</span>
                                <span className="text-zinc-300">{sourceStats.bias}</span>
                                <span>Right</span>
                            </div>
                        </div>

                        {/* Fact Check Record - Detailed View */}
                        <div className="bg-zinc-900/30 border border-zinc-800 rounded-2xl p-6">
                            <div className="flex items-center gap-2 mb-6 text-green-400">
                                <Shield size={20} />
                                <h3 className="font-bold text-lg">Fact Check Ledger</h3>
                            </div>

                            <div className="space-y-6">
                                {/* Accurate Claims List */}
                                <div>
                                    <div className="flex items-center justify-between mb-3">
                                        <span className="flex items-center gap-2 text-zinc-300 font-bold"><CheckCircle2 size={16} className="text-green-500" /> Accurate Claims</span>
                                        <span className="font-mono text-xs bg-green-500/10 text-green-400 px-2 py-1 rounded-full">
                                            {source.history?.accurate?.length || 0} Records
                                        </span>
                                    </div>
                                    <div className="max-h-64 overflow-y-auto pr-2 space-y-2 custom-scrollbar">
                                        {(source.history?.accurate || []).map((fact, i) => {
                                            const isObj = typeof fact === 'object';
                                            const text = isObj ? fact.text : fact;
                                            const url = isObj ? fact.url : '#';

                                            return (
                                                <a
                                                    key={i}
                                                    href={url}
                                                    target="_blank"
                                                    rel="noreferrer"
                                                    className="block text-xs text-zinc-400 bg-zinc-950/50 p-2 rounded border-l-2 border-green-500/50 hover:bg-zinc-900 transition-colors group mb-2"
                                                >
                                                    <div className="flex justify-between items-center mb-1">
                                                        <span className="font-semibold text-zinc-300 group-hover:text-green-400 transition-colors">{text}</span>
                                                        <ExternalLink size={10} className="opacity-0 group-hover:opacity-100 transition-opacity text-green-500" />
                                                    </div>
                                                    <span className="text-[10px] text-zinc-600 font-mono flex gap-2">
                                                        <span>Case #{1000 + i}</span>
                                                        <span className="truncate max-w-[200px] opacity-50">{url}</span>
                                                    </span>
                                                </a>
                                            );
                                        })}
                                    </div>
                                </div>

                                {/* Retracted / False List */}
                                <div>
                                    <div className="flex items-center justify-between mb-3">
                                        <span className="flex items-center gap-2 text-zinc-300 font-bold"><XCircle size={16} className="text-red-500" /> Retractions / Errors</span>
                                        <span className="font-mono text-xs bg-red-500/10 text-red-500 px-2 py-1 rounded-full">
                                            {source.history?.false?.length || 0} Records
                                        </span>
                                    </div>
                                    <div className="max-h-40 overflow-y-auto pr-2 space-y-2 custom-scrollbar">
                                        {(source.history?.false || []).map((fact, i) => {
                                            const isObj = typeof fact === 'object';
                                            const text = isObj ? fact.text : fact;
                                            const url = isObj ? fact.url : '#';

                                            return (
                                                <a
                                                    key={i}
                                                    href={url}
                                                    target="_blank"
                                                    rel="noreferrer"
                                                    className="block text-xs text-zinc-400 bg-zinc-950/50 p-2 rounded border-l-2 border-red-500/50 hover:bg-zinc-900 transition-colors group mb-2"
                                                >
                                                    <div className="flex justify-between items-center p-1">
                                                        <span className="group-hover:text-red-400 transition-colors">{text}</span>
                                                        <ExternalLink size={10} className="opacity-0 group-hover:opacity-100 transition-opacity text-red-500 ml-2" />
                                                    </div>
                                                </a>
                                            );
                                        })}
                                    </div>
                                </div>
                            </div>
                        </div>

                    </div>

                    {/* Right: Charts */}
                    <div className="lg:col-span-2 space-y-6">

                        {/* Authority Gauge */}
                        <div className="bg-zinc-900/30 border border-zinc-800 rounded-2xl p-8 relative overflow-hidden">
                            <div className="absolute top-0 right-0 p-32 bg-violet-500/5 rounded-full blur-3xl" />
                            <h3 className="font-bold text-xl mb-2">Domain Authority Score</h3>
                            <p className="text-zinc-500 text-sm mb-8">Aggregated from SEO metrics, citations, and academic references.</p>

                            <div className="flex items-end gap-4">
                                <span className="text-8xl font-black tracking-tighter text-white">
                                    {sourceStats.authority}
                                </span>
                                <span className="text-2xl font-bold text-zinc-500 mb-4">/ 100</span>
                            </div>
                            {/* Visual Bar */}
                            <div className="w-full h-4 bg-zinc-800 rounded-full mt-4 overflow-hidden">
                                <div
                                    className="h-full bg-gradient-to-r from-blue-600 to-violet-600 transition-all duration-1000 ease-out"
                                    style={{ width: `${sourceStats.authority}%` }}
                                />
                            </div>
                        </div>

                        {/* Timeline */}
                        <div className="bg-zinc-900/30 border border-zinc-800 rounded-2xl p-6">
                            <div className="flex items-center gap-2 mb-6 text-zinc-300">
                                <Clock size={20} />
                                <h3 className="font-bold text-lg">Reliability Trend (5 Years)</h3>
                            </div>
                            <div className="h-64 w-full">
                                <ResponsiveContainer width="100%" height="100%">
                                    <AreaChart data={historyData}>
                                        <defs>
                                            <linearGradient id="colorRel" x1="0" y1="0" x2="0" y2="1">
                                                <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.3} />
                                                <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0} />
                                            </linearGradient>
                                        </defs>
                                        <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
                                        <XAxis dataKey="year" stroke="#52525b" axisLine={false} tickLine={false} />
                                        <YAxis hide domain={[60, 100]} />
                                        <Tooltip
                                            contentStyle={{ backgroundColor: '#18181b', border: '1px solid #27272a' }}
                                        />
                                        <Area
                                            type="monotone"
                                            dataKey="reliability"
                                            stroke="#8b5cf6"
                                            strokeWidth={3}
                                            fillOpacity={1}
                                            fill="url(#colorRel)"
                                        />
                                    </AreaChart>
                                </ResponsiveContainer>
                            </div>
                        </div>

                    </div>
                </div>

            </div>
        </div>
    );
}
