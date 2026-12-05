import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  Bell,
  Check,
  ChevronRight,
  CircleHelp,
  CreditCard,
  Fingerprint,
  Gauge,
  LoaderCircle,
  RefreshCw,
  Search,
  Shield,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  X,
} from 'lucide-react';
import {
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
} from 'recharts';
import { api, type Alert, type AlertStatus, type MetricsSummary, type ModelMetrics, type RiskBand, type Transaction } from './api';

const riskColors: Record<RiskBand, string> = {
  low: '#47d7a1',
  medium: '#f5bc57',
  high: '#ff815e',
  critical: '#f04f69',
};

const money = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'USD',
  maximumFractionDigits: 0,
});

function RiskPill({ band }: { band: RiskBand }) {
  return <span className={`risk-pill ${band}`}>{band}</span>;
}

function MetricCard({
  label,
  value,
  detail,
  icon,
  accent,
  trend,
}: {
  label: string;
  value: string;
  detail: string;
  icon: React.ReactNode;
  accent: string;
  trend?: string;
}) {
  return (
    <article className="metric-card">
      <div className="metric-card-top">
        <span className="metric-icon" style={{ color: accent, background: `${accent}18` }}>{icon}</span>
        {trend && <span className="metric-trend"><ArrowUpRight size={13} /> {trend}</span>}
      </div>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-detail">{detail}</div>
    </article>
  );
}

function AlertInvestigation({
  alert,
  onClose,
  onReview,
  reviewBusy,
}: {
  alert: Alert;
  onClose: () => void;
  onReview: (alert: Alert, status: AlertStatus) => void;
  reviewBusy: boolean;
}) {
  const transaction = alert.transaction;
  const reasons = transaction.explanation?.top_features ?? [];
  return (
    <div className="modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <section className="investigation-panel">
        <header className="investigation-header">
          <div>
            <div className="eyebrow">TRANSACTION INVESTIGATION</div>
            <h2>{transaction.event_id}</h2>
          </div>
          <button className="icon-button" aria-label="Close investigation" onClick={onClose}><X size={18} /></button>
        </header>
        <div className="investigation-risk">
          <div>
            <span className="eyebrow">CALIBRATED FRAUD PROBABILITY</span>
            <strong>{(transaction.fraud_probability * 100).toFixed(1)}%</strong>
          </div>
          <div className="risk-score-box">
            <span>Risk score</span>
            <b>{transaction.risk_score}<small>/100</small></b>
            <RiskPill band={transaction.risk_band} />
          </div>
        </div>
        <div className="detail-grid">
          <div><span>Amount</span><strong>{money.format(transaction.amount)}</strong></div>
          <div><span>Category</span><strong>{transaction.category.replaceAll('_', ' ')}</strong></div>
          <div><span>Event time</span><strong>{new Date(transaction.event_time).toLocaleString()}</strong></div>
          <div><span>Model version</span><strong>{transaction.model_version}</strong></div>
          <div><span>Anomaly percentile</span><strong>{transaction.anomaly_score.toFixed(1)}</strong></div>
          <div><span>Behavior history</span><strong>{transaction.behavior_components.history_count ?? 0} events</strong></div>
        </div>
        <section className="reason-section">
          <div className="section-heading"><Sparkles size={16} /><h3>Model evidence</h3></div>
          <p className="muted small">
            SHAP contributions for the uncalibrated forest output; they explain model behavior, not causation or the calibrated probability.
          </p>
          {reasons.length ? reasons.map((reason) => (
            <div className="reason-row" key={reason.feature}>
              <span className={reason.contribution >= 0 ? 'reason-up' : 'reason-down'}>
                {reason.contribution >= 0 ? <ArrowUpRight size={15} /> : <ArrowDownRight size={15} />}
              </span>
              <span>{reason.feature}</span>
              <b>{reason.contribution >= 0 ? '+' : ''}{reason.contribution.toFixed(3)}</b>
            </div>
          )) : <div className="empty-inline">No model explanation was generated for this risk level.</div>}
          <div className="behavior-callout">
            <Fingerprint size={16} />
            <span>
              Behavioral deviation: {transaction.behavior_deviation_score === null
                ? 'insufficient profile history'
                : `${transaction.behavior_deviation_score.toFixed(0)} / 100 (uncalibrated index)`}
            </span>
          </div>
        </section>
        {alert.status === 'new' && (
          <div className="review-actions">
            <button className="button-secondary" disabled={reviewBusy} onClick={() => onReview(alert, 'reviewed')}>Mark reviewed</button>
            <button className="button-secondary" disabled={reviewBusy} onClick={() => onReview(alert, 'false_positive')}>False positive</button>
            <button className="button-primary" disabled={reviewBusy} onClick={() => onReview(alert, 'confirmed_fraud')}>Confirm fraud</button>
          </div>
        )}
      </section>
    </div>
  );
}

function App() {
  const [summary, setSummary] = useState<MetricsSummary | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [model, setModel] = useState<ModelMetrics | null>(null);
  const [selected, setSelected] = useState<Alert | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const [showScoreForm, setShowScoreForm] = useState(false);
  const [scoreBusy, setScoreBusy] = useState(false);
  const [reviewBusy, setReviewBusy] = useState(false);
  const [scoreResult, setScoreResult] = useState<Transaction | null>(null);
  const [amount, setAmount] = useState('425.00');
  const [category, setCategory] = useState('shopping_net');
  const [profileId, setProfileId] = useState('demo-customer-01');

  const refresh = useCallback(async () => {
    try {
      const [nextSummary, nextAlerts, nextModel] = await Promise.all([
        api.summary(),
        api.alerts(),
        api.modelMetrics(),
      ]);
      setSummary(nextSummary);
      setAlerts(nextAlerts.items);
      setModel(nextModel);
      setLastUpdated(new Date());
      setError('');
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Dashboard could not load');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 10_000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const submitScore = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setScoreBusy(true);
    try {
      const result = await api.score({
        event_id: crypto.randomUUID(),
        event_time: new Date().toISOString(),
        amount: Number(amount),
        currency: 'USD',
        category,
        profile_id: profileId,
        source: 'api',
      });
      setScoreResult(result);
      setShowScoreForm(false);
      await refresh();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Transaction could not be scored');
    } finally {
      setScoreBusy(false);
    }
  };

  const review = async (alert: Alert, status: AlertStatus) => {
    setReviewBusy(true);
    try {
      await api.reviewAlert(alert.id, status);
      setSelected(null);
      await refresh();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Alert review failed');
    } finally {
      setReviewBusy(false);
    }
  };

  const distribution = summary
    ? (Object.entries(summary.risk_distribution) as [RiskBand, number][]).map(([name, value]) => ({
        name,
        value,
        color: riskColors[name],
      }))
    : [];
  const modelMetrics = model?.calibration.test_metrics;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark"><Shield size={22} strokeWidth={2.2} /></div>
          <div><strong>sentinel</strong><span>FINANCIAL SECURITY</span></div>
        </div>
        <div className="workspace-switch"><span className="workspace-dot" /> Research workspace <ChevronRight size={14} /></div>
        <nav className="nav-list" aria-label="Main navigation">
          <div className="nav-label">MONITORING</div>
          <a className="nav-item active" href="#overview"><Gauge size={17} /> Overview <span className="nav-indicator" /></a>
          <a className="nav-item" href="#alerts"><ShieldAlert size={17} /> Fraud alerts {summary?.high_risk_transactions ? <span className="nav-count">{summary.high_risk_transactions}</span> : null}</a>
          <a className="nav-item" href="#transactions"><CreditCard size={17} /> Transactions</a>
          <div className="nav-label nav-label-spaced">INTELLIGENCE</div>
          <a className="nav-item" href="#models"><Activity size={17} /> Model performance</a>
          <a className="nav-item" href="#profiles"><Fingerprint size={17} /> Behavior profiles</a>
        </nav>
        <div className="sidebar-bottom">
          <div className="environment-tag"><span /> SIMULATED DATA</div>
          <div className="user-card"><div className="user-avatar">R</div><div><strong>Research analyst</strong><span>Local environment</span></div><SlidersHorizontal size={15} /></div>
        </div>
      </aside>

      <main className="main-content" id="overview">
        <header className="topbar">
          <div className="breadcrumbs">Monitoring <ChevronRight size={14} /> <strong>Overview</strong></div>
          <div className="topbar-actions">
            <span className="live-status"><span /> LOCAL MONITOR</span>
            <button className="icon-button" aria-label="Search"><Search size={17} /></button>
            <button className="icon-button notification-button" aria-label="Notifications"><Bell size={17} /><i /></button>
            <div className="topbar-avatar">RA</div>
          </div>
        </header>

        <div className="page-wrap">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><span className="eyebrow-line" /> FRAUD INTELLIGENCE CENTER</div>
              <h1>Security overview</h1>
              <p>Monitor transaction risk signals and investigate high-priority activity.</p>
            </div>
            <div className="heading-actions">
              <span className="updated-at">{lastUpdated ? `Updated ${lastUpdated.toLocaleTimeString()}` : 'Connecting…'}</span>
              <button className="button-secondary" onClick={() => void refresh()}><RefreshCw size={15} /> Refresh</button>
              <button className="button-primary" onClick={() => setShowScoreForm(true)}><Sparkles size={15} /> Score transaction</button>
            </div>
          </section>

          {error && <div className="error-banner"><AlertTriangle size={17} /> {error}<button onClick={() => setError('')} aria-label="Dismiss error"><X size={15} /></button></div>}

          {loading && !summary ? (
            <div className="loading-state"><LoaderCircle className="spin" size={22} /> Connecting to scoring service…</div>
          ) : (
            <>
              <section className="metrics-grid">
                <MetricCard label="Transactions processed" value={(summary?.total_transactions ?? 0).toLocaleString()} detail="Events scored by this service" icon={<CreditCard size={18} />} accent="#6d9cff" trend={summary?.total_transactions ? 'LIVE' : undefined} />
                <MetricCard label="High-risk transactions" value={(summary?.high_risk_transactions ?? 0).toLocaleString()} detail={`${((summary?.high_risk_rate ?? 0) * 100).toFixed(2)}% of scored events`} icon={<ShieldAlert size={18} />} accent="#f4776b" />
                <MetricCard label="High-risk value" value={money.format(summary?.suspicious_transaction_value ?? 0)} detail="Sum of high-risk transaction amounts" icon={<Activity size={18} />} accent="#f5bc57" />
                <MetricCard label="Model average precision" value={modelMetrics ? modelMetrics.pr_auc_average_precision.toFixed(3) : '—'} detail="Chronological synthetic holdout" icon={<ShieldCheck size={18} />} accent="#47d7a1" />
              </section>

              <section className="dashboard-grid">
                <article className="panel risk-panel">
                  <div className="panel-heading">
                    <div><div className="eyebrow">SIGNAL DISTRIBUTION</div><h2>Transaction risk</h2></div>
                    <button className="subtle-select">All time <ChevronRight size={13} /></button>
                  </div>
                  <div className="risk-chart-wrap">
                    <div className="donut-wrap">
                      <ResponsiveContainer width="100%" height={210}>
                        <PieChart>
                          <Pie data={distribution} dataKey="value" nameKey="name" innerRadius={66} outerRadius={88} paddingAngle={3} stroke="none">
                            {distribution.map((entry) => <Cell key={entry.name} fill={entry.color} />)}
                          </Pie>
                          <Tooltip contentStyle={{ background: '#101d19', border: '1px solid #293a33', borderRadius: 10, color: '#edf6f1' }} />
                        </PieChart>
                      </ResponsiveContainer>
                      <div className="donut-center"><strong>{(summary?.total_transactions ?? 0).toLocaleString()}</strong><span>transactions</span></div>
                    </div>
                    <div className="risk-legend">
                      {distribution.map((entry) => (
                        <div className="legend-row" key={entry.name}>
                          <span className="legend-dot" style={{ background: entry.color }} />
                          <span className="legend-name">{entry.name}</span>
                          <strong>{entry.value.toLocaleString()}</strong>
                        </div>
                      ))}
                      {!summary?.total_transactions && <div className="empty-inline">Score a transaction to populate risk distribution.</div>}
                    </div>
                  </div>
                </article>

                <article className="panel model-panel" id="models">
                  <div className="panel-heading">
                    <div><div className="eyebrow">HELD-OUT MODEL EVALUATION</div><h2>Model quality</h2></div>
                    <span className="model-badge"><span /> CALIBRATED</span>
                  </div>
                  <div className="model-summary">
                    <div><span>ROC-AUC</span><strong>{modelMetrics?.roc_auc.toFixed(3) ?? '—'}</strong></div>
                    <div><span>PR-AUC / AP</span><strong>{modelMetrics?.pr_auc_average_precision.toFixed(3) ?? '—'}</strong></div>
                    <div><span>Brier score</span><strong>{modelMetrics?.brier_score.toFixed(4) ?? '—'}</strong></div>
                  </div>
                  <div className="model-bars">
                    {modelMetrics && Object.entries(modelMetrics.risk_band_metrics).map(([name, value]) => (
                      <div className="model-bar-row" key={name}>
                        <div className="model-bar-label"><span>{name.replaceAll('_', ' ')}</span><b>{value.alert_count.toLocaleString()} alerts</b></div>
                        <div className="meter-track"><span style={{ width: `${Math.min(value.precision * 100, 100)}%` }} /></div>
                        <small>{(value.precision * 100).toFixed(1)}% precision · {(value.recall * 100).toFixed(1)}% recall</small>
                      </div>
                    ))}
                  </div>
                  <div className="model-footnote"><CircleHelp size={13} /> Results describe the historical synthetic holdout, not live fraud performance.</div>
                </article>
              </section>

              <section className="panel alerts-panel" id="alerts">
                <div className="panel-heading alert-heading">
                  <div><div className="eyebrow">REVIEW QUEUE</div><h2>High-priority alerts <span className="heading-count">{alerts.length}</span></h2></div>
                  <a className="text-link" href="#transactions">View transactions <ChevronRight size={14} /></a>
                </div>
                <div className="table-scroll">
                  <table>
                    <thead><tr><th>TRANSACTION</th><th>TIME</th><th>CATEGORY</th><th>AMOUNT</th><th>RISK</th><th>PROBABILITY</th><th>STATUS</th><th /></tr></thead>
                    <tbody>
                      {alerts.map((alert) => (
                        <tr key={alert.id} onClick={() => setSelected(alert)}>
                          <td><span className="event-id">{alert.transaction.event_id}</span><small>{alert.transaction.model_version}</small></td>
                          <td>{new Date(alert.transaction.event_time).toLocaleString()}</td>
                          <td className="capitalize">{alert.transaction.category.replaceAll('_', ' ')}</td>
                          <td className="amount-cell">{money.format(alert.transaction.amount)}</td>
                          <td><RiskPill band={alert.severity} /></td>
                          <td><span className="probability">{(alert.transaction.fraud_probability * 100).toFixed(1)}%</span></td>
                          <td><span className={`status-tag ${alert.status}`}>{alert.status.replaceAll('_', ' ')}</span></td>
                          <td><button className="row-action" aria-label="Investigate" onClick={(event) => { event.stopPropagation(); setSelected(alert); }}><ChevronRight size={16} /></button></td>
                        </tr>
                      ))}
                      {!alerts.length && <tr><td className="empty-table" colSpan={8}><ShieldCheck size={18} /> No high-risk alerts yet. New alerts appear after scoring.</td></tr>}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="bottom-grid">
                <article className="panel activity-panel" id="transactions">
                  <div className="panel-heading"><div><div className="eyebrow">SYSTEM ACTIVITY</div><h2>Monitoring status</h2></div><span className="live-status"><span /> ACTIVE</span></div>
                  <div className="activity-line"><div className="activity-icon"><Activity size={16} /></div><div><strong>Scoring API</strong><span>Calibrated model and anomaly detector loaded</span></div><span className="activity-ok">OPERATIONAL</span></div>
                  <div className="activity-line"><div className="activity-icon"><Fingerprint size={16} /></div><div><strong>Behavior profiles</strong><span>Per-profile rolling history · cold-start aware</span></div><span className="activity-ok">ACTIVE</span></div>
                  <div className="activity-line"><div className="activity-icon"><ShieldCheck size={16} /></div><div><strong>Alert persistence</strong><span>High-risk threshold: score ≥ 60</span></div><span className="activity-ok">CONNECTED</span></div>
                </article>
                <article className="panel profile-panel" id="profiles">
                  <div className="panel-heading"><div><div className="eyebrow">BEHAVIORAL ANALYTICS</div><h2>Profile signal guide</h2></div><Fingerprint size={18} className="panel-icon" /></div>
                  <div className="profile-guide">
                    <div className="guide-item"><span className="guide-marker amount" /><div><b>Amount deviation</b><span>Compared with the profile’s recent empirical amount history</span></div></div>
                    <div className="guide-item"><span className="guide-marker frequency" /><div><b>Transaction frequency</b><span>Compared with prior one-hour transaction counts</span></div></div>
                    <div className="guide-note">Behavior scores are uncalibrated contextual signals; they are not added to model probabilities.</div>
                  </div>
                </article>
              </section>
            </>
          )}
          <footer className="page-footer"><span>Sentinel Financial Monitoring</span><span>Research prototype · Synthetic transaction data</span></footer>
        </div>
      </main>

      {selected && <AlertInvestigation alert={selected} onClose={() => setSelected(null)} onReview={(alert, status) => void review(alert, status)} reviewBusy={reviewBusy} />}

      {showScoreForm && (
        <div className="modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && setShowScoreForm(false)}>
          <section className="score-modal">
            <header className="investigation-header"><div><div className="eyebrow">LIVE PIPELINE TEST</div><h2>Score transaction</h2></div><button className="icon-button" onClick={() => setShowScoreForm(false)} aria-label="Close"><X size={18} /></button></header>
            <p className="muted">Submits a clearly identified demo event through the same API scoring path.</p>
            <form onSubmit={submitScore}>
              <label>Amount (USD)<input type="number" min="0" step="0.01" value={amount} onChange={(event) => setAmount(event.target.value)} required /></label>
              <label>Merchant category<input value={category} onChange={(event) => setCategory(event.target.value)} maxLength={100} required /></label>
              <label>Synthetic profile ID<input value={profileId} onChange={(event) => setProfileId(event.target.value)} maxLength={200} required /></label>
              <button className="button-primary full-width" type="submit" disabled={scoreBusy}>{scoreBusy ? <LoaderCircle className="spin" size={16} /> : <Sparkles size={16} />} {scoreBusy ? 'Scoring…' : 'Run risk analysis'}</button>
            </form>
          </section>
        </div>
      )}

      {scoreResult && (
        <div className="toast-result">
          {scoreResult.risk_score >= 60 ? <AlertTriangle size={17} /> : <Check size={17} />}
          <span><b>Transaction scored</b><small>{scoreResult.risk_score}/100 · {scoreResult.risk_band} risk</small></span>
          <button onClick={() => setScoreResult(null)} aria-label="Dismiss"><X size={15} /></button>
        </div>
      )}
    </div>
  );
}

export default App;
