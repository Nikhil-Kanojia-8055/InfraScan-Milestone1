
import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import axios from "axios";
import "./style.css";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000/api";
const client = axios.create({ baseURL: API });
const MEDIA_BASE = API.replace(/\/api\/?$/, '');

function App() {
  const [token, setToken] = useState(localStorage.getItem("token") || localStorage.getItem("access_token") || "");
  const [currentUser, setCurrentUser] = useState(null);
  const [adminUsers, setAdminUsers] = useState([]);
  const [auditLogs, setAuditLogs] = useState([]);
  const [roleEdits, setRoleEdits] = useState({});
  const [mode, setMode] = useState("login");
  const [message, setMessage] = useState("");
  const [assets, setAssets] = useState([]);
  const [inspections, setInspections] = useState([]);
  const [mapAssets, setMapAssets] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [maintenanceQueue, setMaintenanceQueue] = useState(null);
  const [historyData, setHistoryData] = useState(null);
  const [historyAsset, setHistoryAsset] = useState(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [auth, setAuth] = useState({
    name: "Nikhil",
    email: "Nikhildemo@gmail.com",
    password: "",
    role: "INFRA_INSPECTOR"
  });
  const [asset, setAsset] = useState({
    infrastructure_id: "BR-003",
    name: "",
    infrastructure_type: "Highway",
    location: "Jabalpur, Madhya Pradesh",
    material_type: "Concrete",
    latitude: "",
    longitude: ""
  });
  const [inspection, setInspection] = useState({
    asset_id: "1",
    notes: "Initial visual inspection"
  });
  const [inspectionId, setInspectionId] = useState("");
  const [file, setFile] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [busy, setBusy] = useState(false);
  const [activeTab, setActiveTab] = useState("analytics");

  const headers = { Authorization: `Bearer ${token}` };

  async function loadData(currentToken = token, role = currentUser?.role) {
    const h = { Authorization: `Bearer ${currentToken}` };
    const isInspector = role === "INFRA_INSPECTOR";
    const analyticsPath = isInspector ? "/analytics/summary" : "/analytics/global-summary";
    const maintenancePath = isInspector ? "/maintenance/queue" : "/maintenance/global-queue";

    const [assetResponse, inspectionResponse, mapResponse, analyticsResponse, maintenanceResponse] = await Promise.all([
      client.get("/assets", { headers: h }),
      client.get("/inspections", { headers: h }).catch(() => ({ data: [] })),
      client.get("/assets/map", { headers: h }).catch(() => ({ data: [] })),
      client.get(analyticsPath, { headers: h }).catch(() => ({ data: null })),
      client.get(maintenancePath, { headers: h }).catch(() => ({ data: null }))
    ]);

    setAssets(Array.isArray(assetResponse.data) ? assetResponse.data : []);
    setInspections(Array.isArray(inspectionResponse.data) ? inspectionResponse.data : []);
    setMapAssets(Array.isArray(mapResponse.data) ? mapResponse.data : []);
    setAnalytics(analyticsResponse.data || null);
    setMaintenanceQueue(maintenanceResponse.data || null);
  }

  async function loadAdminData(currentToken = token) {
    const h = { Authorization: `Bearer ${currentToken}` };
    const [usersResponse, auditResponse] = await Promise.all([
      client.get("/admin/users", { headers: h }),
      client.get("/admin/audit-logs", { headers: h })
    ]);

    setAdminUsers(Array.isArray(usersResponse.data.users) ? usersResponse.data.users : []);
    setAuditLogs(Array.isArray(auditResponse.data.logs) ? auditResponse.data.logs : []);
  }

  async function updateUserRole(userId, newRole) {
    setBusy(true);
    setMessage("");

    try {
      await client.patch(`/admin/users/${userId}/role`, { role: newRole }, { headers });
      await loadAdminData();
      setMessage(`User ${userId} role updated successfully.`);
    } catch (error) {
      setMessage(error.response?.data?.detail || "Could not update user role.");
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    if (!token) {
      setCurrentUser(null);
      return;
    }

    let active = true;

    async function loadAuthenticatedDashboard() {
      try {
        const response = await client.get("/auth/me", {
          headers: { Authorization: `Bearer ${token}` }
        });

        if (!active) return;

        setCurrentUser(response.data);
        await loadData(token, response.data.role);

        if (response.data.role === "ADMIN") {
          await loadAdminData(token);
        } else {
          setAdminUsers([]);
          setAuditLogs([]);
        }
      } catch (error) {
        if (!active) return;
        setCurrentUser(null);
        setMessage(`Dashboard request failed (${error.response?.status || "No HTTP response"}): ${error.response?.data?.detail || error.message || "Unknown error"}`);
      }
    }

    loadAuthenticatedDashboard();

    return () => {
      active = false;
    };
  }, [token]);
  async function authGo(e) {
    e.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      if (mode === "register") {
        await client.post("/auth/register", auth);
      }
      const response = await client.post("/auth/login", {
        email: auth.email,
        password: auth.password
      });
      const newToken = response.data.access_token;
      localStorage.setItem("token", newToken);
      setToken(newToken);
      setMessage("Login successful.");
    } catch (error) {
      setMessage(error.response?.data?.detail || "Login failed. Check your credentials.");
    } finally {
      setBusy(false);
    }
  }

  async function addAsset(e) {
    e.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const payload = {
        ...asset,
        latitude: asset.latitude.trim() === "" ? null : Number(asset.latitude),
        longitude: asset.longitude.trim() === "" ? null : Number(asset.longitude)
      };
      await client.post("/assets", payload, { headers });
      setMessage("Infrastructure asset created successfully.");
      await loadData();
    } catch (error) {
      setMessage(error.response?.data?.detail || "Could not create asset.");
    } finally {
      setBusy(false);
    }
  }

  async function createInspection(e) {
    e.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      const response = await client.post(
        "/inspections",
        { asset_id: Number(inspection.asset_id), notes: inspection.notes },
        { headers }
      );
      const id = response.data.id;
      setInspectionId(String(id));
      setMessage(`Inspection created successfully. Inspection ID: ${id}`);
      await loadData();
    } catch (error) {
      setMessage(error.response?.data?.detail || "Could not create inspection.");
    } finally {
      setBusy(false);
    }
  }

  async function downloadReport(item, format) {
    setMessage("");
    try {
      const response = await client.get(
        `/reports/inspections/${item.id}/export`,
        { headers, params: { format }, responseType: "blob" }
      );
      const blob = new Blob([response.data], {
        type: response.headers["content-type"] || "application/octet-stream"
      });
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `InfraScan_${item.inspection_id || item.id}.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
      setMessage(`${format.toUpperCase()} inspection report downloaded.`);
    } catch (error) {
      setMessage(`Could not export ${format.toUpperCase()} report. Check inspection access and try again.`);
    }
  }

  async function viewHistory(item) {
    setHistoryAsset(item);
    setHistoryData(null);
    setHistoryError("");
    setHistoryLoading(true);
    try {
      const response = await client.get(`/assets/${item.id}/history`, { headers });
      setHistoryData(response.data);
    } catch (error) {
      setHistoryError(error.response?.data?.detail || "Could not load inspection history.");
    } finally {
      setHistoryLoading(false);
    }
  }

  async function uploadImage(e) {
    e.preventDefault();
    if (!file || !inspectionId) {
      setMessage("Select an image and create an inspection first.");
      return;
    }
    setBusy(true);
    setMessage("");
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await client.post(
        `/images/inspection/${inspectionId}/upload`,
        body,
        { headers: { ...headers, "Content-Type": "multipart/form-data" } }
      );
      setAnalysis(response.data);
      setMessage(`Image uploaded successfully. Image ID: ${response.data.image_id}`);
      setFile(null);

      await loadData().catch(() => {});
    } catch (error) {
      setMessage(error.response?.data?.detail || "Image upload failed.");
    } finally {
      setBusy(false);
    }
  }

  function logout() {
    localStorage.removeItem("token");
    localStorage.removeItem("access_token");
    setToken("");
    setCurrentUser(null);
    setAssets([]);
    setInspections([]);
    setMapAssets([]);
    setAnalytics(null);
    setMaintenanceQueue(null);
    setHistoryData(null);
    setHistoryAsset(null);
    setAnalysis(null);
    setAdminUsers([]);
    setAuditLogs([]);
    setRoleEdits({});
    setMessage("Logged out.");
  }

  if (!token) {
    return (
      <main className="center">
        <form className="card" onSubmit={authGo}>
          <h1>Infra<span>Scan</span></h1>
          <p>Infrastructure Inspection Platform</p>
          <button type="button" onClick={() => setMode(mode === "login" ? "register" : "login")}>
            {mode === "login" ? "Switch to Register" : "Switch to Login"}
          </button>
          {mode === "register" && (
            <input placeholder="Name" value={auth.name}
              onChange={e => setAuth({ ...auth, name: e.target.value })} required />
          )}
          <input type="email" placeholder="Email" value={auth.email}
            onChange={e => setAuth({ ...auth, email: e.target.value })} required />
          <input type="password" placeholder="Password" value={auth.password}
            onChange={e => setAuth({ ...auth, password: e.target.value })} required />
          <button disabled={busy}>{busy ? "Please wait..." : "Continue"}</button>
          <p>{message}</p>
        </form>
      </main>
    );
  }

  return (
    <main>
      <header>
        <h1>Infra<span>Scan</span></h1>
        <button onClick={logout}>Logout</button>
      </header>

      <section className="hero">
        <h2>Inspection Control Center</h2>
        <p>Manage infrastructure, inspect assets and upload damage images.</p>

      </section>
        <nav className="dashboard-tabs" aria-label="Dashboard sections">
          <button type="button" className={activeTab === "map" ? "active" : ""} onClick={() => setActiveTab("map")}>Inspection Map</button>
          <button type="button" className={activeTab === "analytics" ? "active" : ""} onClick={() => setActiveTab("analytics")}>Inspection Analytics</button>
          <button type="button" className={activeTab === "notifications" ? "active" : ""} onClick={() => setActiveTab("notifications")}>Notifications &amp; Alerts</button>
          <button type="button" className={activeTab === "maintenance" ? "active" : ""} onClick={() => setActiveTab("maintenance")}>Maintenance Prioritization Queue</button>
          <button type="button" className={activeTab === "inspections" ? "active" : ""} onClick={() => setActiveTab("inspections")}>
            Inspections <span className="tab-count inspection-count">{inspections.length}</span>
          </button>
          <button type="button" className={activeTab === "assets" ? "active" : ""} onClick={() => setActiveTab("assets")}>
            Assets <span className="tab-count asset-count">{assets.length}</span>
          </button>
        </nav>

      {currentUser?.role === "ADMIN" && activeTab === "assets" && (
        <section className="card dashboard-card admin-panel">
          <h2>Admin Control Panel</h2>
          <p>Manage registered accounts and review recorded role changes.</p>

          <h3>User Management ({adminUsers.length})</h3>
          {adminUsers.length === 0 ? (
            <p>No user records are available.</p>
          ) : adminUsers.map(item => (
            <article key={item.id} className="summary-row">
              <div>
                <strong>{item.name}</strong>
                <p>{item.email}</p>
                <small>User ID: {item.id} | Current role: {item.role}</small>
              </div>
              <select
                value={roleEdits[item.id] || item.role}
                disabled={busy || item.id === currentUser?.id}
                onChange={e => setRoleEdits({
                  ...roleEdits,
                  [item.id]: e.target.value
                })}
              >
                <option value="INFRA_INSPECTOR">Inspector</option>
                <option value="CIVIL_ENGINEER">Civil Engineer</option>
                <option value="INFRA_MANAGER">Infra Manager</option>
                <option value="MAINTENANCE_ENGINEER">Maintenance Engineer</option>
                <option value="ADMIN">Admin</option>
              </select>
              <button
                type="button"
                disabled={busy || item.id === currentUser?.id ||
                  (roleEdits[item.id] || item.role) === item.role}
                onClick={() => updateUserRole(item.id, roleEdits[item.id] || item.role)}
              >
                Update Role
              </button>
            </article>
          ))}

          <h3>Recorded Audit Logs ({auditLogs.length})</h3>
          {auditLogs.length === 0 ? (
            <p>No role-change audit records have been recorded yet.</p>
          ) : auditLogs.map(item => (
            <article key={item.id} className="summary-row">
              <strong>{item.action}</strong>
              <p>Actor ID: {item.actor_user_id} | Target ID: {item.target_user_id ?? "N/A"}</p>
              <p>{item.previous_role || "N/A"} {" -> "} {item.new_role || "N/A"}</p>
              <small>{item.details || "No additional details"} | {item.created || "Time unavailable"}</small>
            </article>
          ))}
          <small>Audit history currently records user role changes only.</small>
        </section>
      )}
      {(activeTab === "analytics" || activeTab === "map") && (
      <div className="dashboard-grid">
        {activeTab === "analytics" && (
        <section className="card dashboard-card">
          <h2>Inspection Analytics</h2>
          {analytics ? (
            <>
              <div className="analysis-metrics">
                <article><small>Assets</small><strong>{analytics.asset_count ?? 0}</strong></article>
                <article><small>Inspections</small><strong>{analytics.inspection_count ?? 0}</strong></article>
                <article><small>Images</small><strong>{analytics.image_count ?? 0}</strong></article>
                <article><small>Analysed Images</small><strong>{analytics.analysed_image_count ?? 0}</strong></article>
                <article><small>Detections</small><strong>{analytics.detection_count ?? 0}</strong></article>
                <article><small>Manual Reviews</small><strong>{analytics.manual_review_count ?? 0}</strong></article>
              </div>
              <h3>Damage Priority Summary</h3>
              {Object.entries(analytics.priority_counts || {}).map(([priority, count]) => (
                <article key={priority} className="summary-row">
                  <strong>{priority.replace("_", " ")}</strong><span>{count}</span>
                </article>
              ))}
              <h3>Damage Classes</h3>
              {Object.keys(analytics.damage_class_counts || {}).length ? (
                Object.entries(analytics.damage_class_counts).map(([name, count]) => (
                  <article key={name} className="summary-row">
                    <strong>{name}</strong><span>{count}</span>
                  </article>
                ))
              ) : <p>No damage detections recorded yet.</p>}
            </>
          ) : <p>Analytics are currently unavailable.</p>}
        </section>
        )}

        {activeTab === "map" && (
        <section className="card dashboard-card">
          <h2>Infrastructure Map</h2>
          <p>Asset locations based on stored coordinates.</p>
          {mapAssets.length ? mapAssets.map(item => (
            <article key={item.id}>
              <b>{item.name}</b>
              <p>{item.location}</p>
              <small>Latitude: {item.latitude} | Longitude: {item.longitude}</small>
              <a
                href={`https://www.openstreetmap.org/?mlat=${item.latitude}&mlon=${item.longitude}#map=16/${item.latitude}/${item.longitude}`}
                target="_blank"
                rel="noreferrer"
              >
                Open location in OpenStreetMap
              </a>
            </article>
          )) : <p>No asset coordinates are available.</p>}
          <small>Current Jabalpur coordinates are approximate demo locations.</small>
        </section>
        )}
      </div>
      )}

      {activeTab === "notifications" && (
      <section className="card dashboard-card notification-panel">
        <h2>Notifications &amp; Alerts</h2>
        {maintenanceQueue ? (
          <>
            {(maintenanceQueue.items || []).filter(item =>
              ["HIGH", "MEDIUM", "MANUAL_REVIEW"].includes(
                String(item.priority).toUpperCase()
              )
            ).length > 0 ? (
              <>
                <p>
                  {(maintenanceQueue.items || []).filter(item =>
                    ["HIGH", "MEDIUM", "MANUAL_REVIEW"].includes(
                      String(item.priority).toUpperCase()
                    )
                  ).length} actionable alert(s) require attention.
                </p>
                {(maintenanceQueue.items || []).filter(item =>
                  ["HIGH", "MEDIUM", "MANUAL_REVIEW"].includes(
                    String(item.priority).toUpperCase()
                  )
                ).map(item => (
                  <article key={item.asset_id} className="notification-item">
                    <strong>{item.asset_name} ({item.infrastructure_id})</strong>
                    <p>Priority: {item.priority.replace("_", " ")}</p>
                    <p>{item.reason}</p>
                    <p><b>Recommended action:</b> {item.recommended_action}</p>
                    <small>Inspection ID: {item.inspection_id ?? "Not available"}</small>
                  </article>
                ))}
              </>
            ) : <p>No active high, medium, or manual-review alerts.</p>}
          </>
        ) : <p>Alerts are currently unavailable.</p>}
        <small>Preliminary AI-assisted alerts only. Engineering review is required.</small>
      </section>
      )}
      {activeTab === "maintenance" && (
      <section className="card dashboard-card">
        <h2>Maintenance Prioritization Queue</h2>
        {maintenanceQueue ? (
          <>
            <div className="assessment-grid">
              <article><small>High Priority</small><strong>{maintenanceQueue.high_priority ?? 0}</strong></article>
              <article><small>Manual Review</small><strong>{maintenanceQueue.manual_review ?? 0}</strong></article>
              <article><small>Medium Priority</small><strong>{maintenanceQueue.medium_priority ?? 0}</strong></article>
              <article><small>Low Priority</small><strong>{maintenanceQueue.low_priority ?? 0}</strong></article>
            </div>
            {maintenanceQueue.items?.length ? maintenanceQueue.items.map(item => (
              <article key={item.asset_id} className="summary-row">
                <strong>{item.asset_name} ({item.infrastructure_id})</strong>
                <p>Priority: {item.priority.replace("_", " ")}</p>
                <p>{item.reason}</p>
                <p><b>Recommended action:</b> {item.recommended_action}</p>
                <small>Images assessed: {item.assessed_image_count}/{item.image_count} | Detections: {item.detection_count}</small>
              </article>
            )) : <p>No maintenance queue items are available.</p>}
          </>
        ) : <p>Maintenance queue is currently unavailable.</p>}
        <small>Preliminary AI-assisted triage only. Engineering review is required; this is not a structural safety certification.</small>
      </section>
      )}

      {(activeTab === "assets" || activeTab === "inspections") && (
      <div className="grid">
        {currentUser?.role === "ADMIN" && activeTab === "assets" && (
        <form className="card" onSubmit={addAsset}>
          <h2>Add Infrastructure</h2>
          {Object.entries(asset).map(([key, value]) => (
            <input
              key={key}
              type={key === "latitude" || key === "longitude" ? "number" : "text"}
              step={key === "latitude" || key === "longitude" ? "any" : undefined}
              placeholder={key}
              value={value}
              onChange={e => setAsset({ ...asset, [key]: e.target.value })}
              required={key !== "latitude" && key !== "longitude"}
            />
          ))}
          <button disabled={busy}>Create Asset</button>
        </form>
        )}

        {activeTab === "assets" && (
        <section className="card">
          <h2>Assets ({assets.length})</h2>
          {assets.map(item => (
            <article className="asset-item-card" key={item.id}>
              <b>{item.name}</b>
              <p>{item.infrastructure_type} | {item.location}</p>
              <small>{item.infrastructure_id} | {item.material_type || "N/A"}</small>
              <button className="history-action-btn" type="button" onClick={() => viewHistory(item)}>
                View Inspection History
              </button>
            </article>
          ))}
        </section>
        )}

{currentUser?.role === "INFRA_INSPECTOR" && activeTab === "inspections" && (
        <form className="card" onSubmit={createInspection}>
          <h2>Create Inspection</h2>
          <label htmlFor="asset">Select infrastructure</label>
          <select id="asset" value={inspection.asset_id}
            onChange={e => setInspection({ ...inspection, asset_id: e.target.value })} required>
            {assets.map(item => (
              <option key={item.id} value={item.id}>
                {item.name} (ID: {item.id})
              </option>
            ))}
          </select>
          <textarea placeholder="Inspection notes" value={inspection.notes}
            onChange={e => setInspection({ ...inspection, notes: e.target.value })} required />
          <button disabled={busy || assets.length === 0}>Create Inspection</button>
        </form>
        )}
{currentUser?.role === "INFRA_INSPECTOR" && activeTab === "inspections" && (

        <form className="card" onSubmit={uploadImage}>
          <h2>Upload Crack Image</h2>
          <label htmlFor="inspectionId">Inspection ID</label>
          <input id="inspectionId" type="number" min="1" value={inspectionId}
            onChange={e => setInspectionId(e.target.value)} placeholder="Create an inspection first" required />
          <input type="file" accept="image/*" onChange={e => setFile(e.target.files?.[0] || null)} required />
          <button disabled={busy || !file || !inspectionId}>Upload Image</button>
        </form>
        )}

        {activeTab === "inspections" && (
        <section className="card">
          <h2>Inspections ({inspections.length})</h2>
          {inspections.length === 0 ? (
            <p>Inspection history endpoint may not be available yet. You can still create inspections above.</p>
          ) : inspections.map((item, index) => (
            <article key={item.id ?? index}>
              <b>{item.inspection_id || `Inspection ${item.id}`}</b>
              <p>Asset ID: {item.asset_id} | Status: {item.status || "Created"}</p>
              <p>Database Inspection ID: {item.id}</p>
              {currentUser?.role === "INFRA_INSPECTOR" && activeTab === "inspections" && (
                <button type="button" onClick={() => {
                  setInspectionId(String(item.id));
                  setMessage(`Inspection ${item.inspection_id || item.id} selected for image upload.`);
                }}>
                  Use for Upload
                </button>
              )}
              <div className="report-export-actions">
                <button type="button" onClick={() => downloadReport(item, "pdf")}>Download PDF</button>
                <button type="button" onClick={() => downloadReport(item, "csv")}>Download CSV</button>
                <button type="button" onClick={() => downloadReport(item, "xlsx")}>Download Excel</button>
              </div>
            </article>
          ))}
        </section>
        )}
      </div>
      )}
      {activeTab === "assets" && historyAsset && (
        <section className="card history-card">
          <h2>Inspection History: {historyAsset.name}</h2>
          {historyLoading && <p>Loading inspection history...</p>}
          {historyError && <p role="alert">{historyError}</p>}
          {historyData && (
            <>
              <p>Total inspections: {historyData.inspections?.length || 0}</p>
              {historyData.inspections?.length >= 2 && (() => {
                const summarize = (inspection) => {
                  const images = inspection.images || [];
                  const assessments = images.map(image => image.assessment).filter(Boolean);
                  const ranks = { LOW: 1, MEDIUM: 2, HIGH: 3 };
                  const valid = assessments.length > 0 &&
                    assessments.every(item => ranks[String(item.priority).toUpperCase()]);

                  const priority = valid
                    ? assessments.reduce((worst, item) =>
                        ranks[String(item.priority).toUpperCase()] > ranks[worst]
                          ? String(item.priority).toUpperCase()
                          : worst, "LOW")
                    : "INCONCLUSIVE";

                  const totalDetections = assessments.reduce(
                    (sum, item) => sum + Number(item.detection_count || 0), 0
                  );

                  return {
                    inspection,
                    priority,
                    averageDetections: assessments.length ? totalDetections / assessments.length : null,
                    assessedImages: assessments.length,
                    uploadedImages: images.length,
                    valid
                  };
                };

                const latest = summarize(historyData.inspections[0]);
                const previous = summarize(historyData.inspections[1]);

                let trend = "Insufficient Data";
                if (latest.valid && previous.valid) {
                  const ranks = { LOW: 1, MEDIUM: 2, HIGH: 3 };
                  if (ranks[latest.priority] > ranks[previous.priority]) trend = "Worsened";
                  else if (ranks[latest.priority] < ranks[previous.priority]) trend = "Improved";
                  else trend = "Unchanged";
                }

                return (
                  <section className="assessment-panel">
                    <h3>Historical Condition Comparison</h3>
                    <div className="assessment-grid">
                      <article>
                        <small>Latest Inspection</small>
                        <strong>{latest.priority}</strong>
                      </article>
                      <article>
                        <small>Previous Inspection</small>
                        <strong>{previous.priority}</strong>
                      </article>
                      <article>
                        <small>Condition Trend</small>
                        <strong>{trend}</strong>
                      </article>
                      <article>
                        <small>Latest Avg. Detections/Image</small>
                        <strong>{latest.averageDetections === null ? "N/A" : latest.averageDetections.toFixed(2)}</strong>
                        <small>{latest.assessedImages} of {latest.uploadedImages} images analysed</small>
                      </article>
                      <article>
                        <small>Previous Avg. Detections/Image</small>
                        <strong>{previous.averageDetections === null ? "N/A" : previous.averageDetections.toFixed(2)}</strong>
                        <small>{previous.assessedImages} of {previous.uploadedImages} images analysed</small>
                      </article>
                    </div>
                    <p>
                      Latest: {latest.inspection.inspection_id || "N/A"} |
                      Previous: {previous.inspection.inspection_id || "N/A"}
                    </p>
                    {!latest.valid || !previous.valid ? (
                      <small>
                        A reliable condition trend cannot be calculated because one or both
                        inspections contain missing or inconclusive assessments. Manual review is recommended.
                      </small>
                    ) : (
                      <small>
                        Trend is based on the highest recorded assessment priority in each inspection.
                        Detection averages depend on the images uploaded.
                      </small>
                    )}
                  </section>
                );
              })()}
              {!historyData.inspections?.length ? (
                <p>No inspection history is available for this asset.</p>
              ) : historyData.inspections.map((inspectionItem, index) => (
                <article key={inspectionItem.inspection_id || index}>
                  <strong>{inspectionItem.inspection_id || `Inspection ${index + 1}`}</strong>
                  <p>Date: {inspectionItem.inspection_date
                    ? new Date(inspectionItem.inspection_date).toLocaleString()
                    : "Not available"}</p>
                  <p>Status: {inspectionItem.status || "N/A"}</p>
                  <p>Notes: {inspectionItem.notes || "None"}</p>
                  <h4>Uploaded Images ({inspectionItem.images?.length || 0})</h4>
                  {inspectionItem.images?.map((imageItem, imageIndex) => (
                    <div className="history-image" key={imageItem.image_id || imageIndex}>
                      <strong>Image ID: {imageItem.image_id ?? imageItem.id ?? "N/A"}</strong>
                      <p>Quality: {imageItem.quality || "Unknown"}</p>
                      <p>{imageItem.message}</p>
                      {imageItem.assessment ? (
                        <>
                          <p>Priority: <strong>{imageItem.assessment.priority}</strong></p>
                          <p>Assessment: {imageItem.assessment.status}</p>
                          <p>Detections: {imageItem.assessment.detection_count}</p>
                          <p>Manual review: {imageItem.assessment.manual_review ? "Required" : "No"}</p>
                          <small>{imageItem.assessment.reason}</small>
                        </>
                      ) : <p>AI assessment not stored for this older image.</p>}
                      {imageItem.detections?.length > 0 && (
                        <ul>
                          {imageItem.detections.map((detection, detectionIndex) => (
                            <li key={detectionIndex}>
                              {detection.class_name} ? {(detection.confidence * 100).toFixed(1)}% confidence
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  ))}
                </article>
              ))}
            </>
          )}
          <button type="button" onClick={() => {
            setHistoryAsset(null);
            setHistoryData(null);
            setHistoryError("");
          }}>
            Close History
          </button>
        </section>
      )}

      {activeTab === "inspections" && analysis && (
        <section className="card analysis-card">
          <h2>AI Image Analysis</h2>

          <div className={`quality-banner ${analysis.quality === "PASS" ? "pass" : "review"}`}>
            <strong>Image Quality: {analysis.quality}</strong>
            <p>{analysis.message}</p>
          </div>

          <div className="analysis-metrics">
            <article>
              <small>Blur Score</small>
              <strong>{analysis.blur_score}</strong>
            </article>
            <article>
              <small>Brightness Score</small>
              <strong>{analysis.brightness_score}</strong>
            </article>
            <article>
              <small>Damage Detections</small>
              <strong>{analysis.detection_count}</strong>
            </article>
            <article>
              <small>Image ID</small>
              <strong>{analysis.image_id}</strong>
            </article>
          </div>

          {analysis.severity_assessment && (
            <section className="assessment-panel">
              <h3>Damage Severity Assessment</h3>

              <div className="assessment-grid">
                <article>
                  <small>Priority</small>
                  <strong>{analysis.severity_assessment.priority}</strong>
                </article>
                <article>
                  <small>Assessment Status</small>
                  <strong>{analysis.severity_assessment.status}</strong>
                </article>
                <article>
                  <small>Average Confidence</small>
                  <strong>{(analysis.severity_assessment.average_confidence * 100).toFixed(1)}%</strong>
                </article>
                <article>
                  <small>Maximum Detected Area</small>
                  <strong>{(analysis.severity_assessment.max_bbox_coverage * 100).toFixed(2)}%</strong>
                </article>
              </div>

              <p><strong>Reason:</strong> {analysis.severity_assessment.reason}</p>
              <p><strong>Detected Classes:</strong> {analysis.severity_assessment.detected_classes?.join(", ") || "None"}</p>
              <p>
                <strong>Manual Review:</strong>{" "}
                {analysis.severity_assessment.manual_review ? "Recommended" : "Not flagged"}
              </p>
              <small>Preliminary AI screening only. This is not a structural safety certification.</small>
            </section>
          )}
          <section className="assessment-panel">
            <h3>Crack Length and Width Estimation</h3>
            <div className="assessment-grid">
              <article>
                <small>Crack Length</small>
                <strong>Not Measured</strong>
              </article>
              <article>
                <small>Crack Width</small>
                <strong>Not Measured</strong>
              </article>
              <article>
                <small>Calibration Status</small>
                <strong>Required</strong>
              </article>
              <article>
                <small>Measurement Unit</small>
                <strong>Millimetres (mm)</strong>
              </article>
            </div>
            <p>
              Measurements are unavailable because no calibrated image or
              pixel-to-millimetre reference has been provided.
            </p>
            <small>
              Actual crack dimensions must not be inferred from YOLO bounding
              boxes alone.
            </small>
          </section>

                    {analysis.segmentation && (
            <section className="assessment-panel">
              <h3>U-Net Crack Segmentation</h3>
              <div className="assessment-grid">
                <article>
                  <small>Segmentation Status</small>
                  <strong>{analysis.segmentation.status}</strong>
                </article>
                <article>
                  <small>Crack-like Pixel Ratio</small>
                  <strong>
                    {analysis.segmentation.status === "success"
                      ? `${analysis.segmentation.crack_pixel_ratio_percent}%`
                      : "Unavailable"}
                  </strong>
                </article>
                <article>
                  <small>Model</small>
                  <strong>{analysis.segmentation.model}</strong>
                </article>
                <article>
                  <small>Threshold</small>
                  <strong>{analysis.segmentation.threshold ?? "N/A"}</strong>
                </article>
              </div>
              <p>
                Pixel ratio is the percentage of image pixels classified by
                U-Net as crack-like. It is not physical crack area, length,
                width, or a structural safety rating.
              </p>
            </section>
          )}
<h3>Detection Details</h3>
          {analysis.detections?.length > 0 ? (
            analysis.detections.map((item, index) => (
              <article key={index}>
                <strong>{item.class_name}</strong>
                <p>Confidence: {(item.confidence * 100).toFixed(1)}%</p>
                <small>Bounding box: {item.bounding_box.join(", ")}</small>
              </article>
            ))
          ) : (
            <p>No damage objects were detected by YOLO in this image.</p>
          )}

          <h3>Image Comparison</h3>
          <div className="image-comparison">
            <div>
              <h4>Original Image</h4>
              <img
                src={`${MEDIA_BASE}${analysis.original_url}`}
                alt="Original uploaded infrastructure image"
              />
            </div>
            <div>
              <h4>AI Processed Image</h4>
              <img
                src={`${MEDIA_BASE}${analysis.processed_url}`}
                alt="AI processed image with detection boxes"
              />
            </div>
            {analysis.xai_url && (
              <div>
                <h4>EigenCAM Feature Activation</h4>
                <img
                  src={`${MEDIA_BASE}${analysis.xai_url}`}
                  alt="EigenCAM feature activation visualization"
                />
                <p>
                  Visualizes model feature activations. It is not a causal
                  explanation or a physical damage measurement.
                </p>
              </div>
            )}
            {analysis.segmentation?.status === "success" && (
              <>
                <div>
                  <h4>U-Net Crack Segmentation Mask</h4>
                  <img
                    src={`${MEDIA_BASE}${analysis.segmentation.mask_url}`}
                    alt="U-Net predicted crack segmentation mask"
                  />
                </div>
                <div>
                  <h4>U-Net Segmentation Overlay</h4>
                  <img
                    src={`${MEDIA_BASE}${analysis.segmentation.overlay_url}`}
                    alt="U-Net crack segmentation overlay"
                  />
                </div>
              </>
            )}
          </div>
        </section>
      )}
      <p role="status">{message}</p>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
