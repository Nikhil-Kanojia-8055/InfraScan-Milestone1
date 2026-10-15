
import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import axios from "axios";
import "./style.css";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000/api";
const client = axios.create({ baseURL: API });

function App() {
  const [token, setToken] = useState(localStorage.getItem("token") || localStorage.getItem("access_token") || "");
  const [mode, setMode] = useState("login");
  const [message, setMessage] = useState("");
  const [assets, setAssets] = useState([]);
  const [inspections, setInspections] = useState([]);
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
    material_type: "Concrete"
  });
  const [inspection, setInspection] = useState({
    asset_id: "1",
    notes: "Initial visual inspection"
  });
  const [inspectionId, setInspectionId] = useState("");
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);

  const headers = { Authorization: `Bearer ${token}` };

  async function loadData(currentToken = token) {
    const h = { Authorization: `Bearer ${currentToken}` };
    const [assetResponse, inspectionResponse] = await Promise.all([
      client.get("/assets", { headers: h }),
      client.get("/inspections", { headers: h }).catch(() => ({ data: [] }))
    ]);
    setAssets(Array.isArray(assetResponse.data) ? assetResponse.data : []);
    setInspections(Array.isArray(inspectionResponse.data) ? inspectionResponse.data : []);
  }

  useEffect(() => {
    if (token) {
      loadData().catch(() => {
        setMessage("Could not load data. Please log in again.");
      });
    }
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
      await client.post("/assets", asset, { headers });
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
      setMessage(
        `Image uploaded. Image ID: ${response.data.image_id}. Quality: ${response.data.quality}. ${response.data.message || ""}`
      );
      setFile(null);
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
    setAssets([]);
    setInspections([]);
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

      <div className="grid">
        <form className="card" onSubmit={addAsset}>
          <h2>Add Infrastructure</h2>
          {Object.entries(asset).map(([key, value]) => (
            <input key={key} placeholder={key} value={value}
              onChange={e => setAsset({ ...asset, [key]: e.target.value })} required />
          ))}
          <button disabled={busy}>Create Asset</button>
        </form>

        <section className="card">
          <h2>Assets ({assets.length})</h2>
          {assets.map(item => (
            <article key={item.id}>
              <b>{item.name}</b>
              <p>{item.infrastructure_type} · {item.location}</p>
              <small>{item.infrastructure_id} · {item.material_type || "N/A"}</small>
            </article>
          ))}
        </section>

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

        <form className="card" onSubmit={uploadImage}>
          <h2>Upload Crack Image</h2>
          <label htmlFor="inspectionId">Inspection ID</label>
          <input id="inspectionId" type="number" min="1" value={inspectionId}
            onChange={e => setInspectionId(e.target.value)} placeholder="Create an inspection first" required />
          <input type="file" accept="image/*" onChange={e => setFile(e.target.files?.[0] || null)} required />
          <button disabled={busy || !file || !inspectionId}>Upload Image</button>
        </form>

        <section className="card">
          <h2>Inspections ({inspections.length})</h2>
          {inspections.length === 0 ? (
            <p>Inspection history endpoint may not be available yet. You can still create inspections above.</p>
          ) : inspections.map((item, index) => (
            <article key={item.id ?? index}>
              <b>{item.inspection_id || `Inspection ${item.id}`}</b>
              <p>Asset ID: {item.asset_id} · Status: {item.status || "Created"}</p>
            </article>
          ))}
        </section>
      </div>
      <p role="status">{message}</p>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
