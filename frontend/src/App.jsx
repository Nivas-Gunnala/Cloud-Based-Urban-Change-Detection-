import { useEffect, useRef, useState } from "react";
import { API_BASE_URL, apiUrl, assetUrl } from "./config.js";

const MAX_FILE_SIZE = 10 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/png", "image/jpeg", "image/webp"];

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [backend, setBackend] = useState("checking");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [preFile, setPreFile] = useState(null);
  const [postFile, setPostFile] = useState(null);
  const [prePreview, setPrePreview] = useState("");
  const [postPreview, setPostPreview] = useState("");
  const [mapResult, setMapResult] = useState(null);
  const [mapBusy, setMapBusy] = useState(false);
  const [mapError, setMapError] = useState("");
  const fileInput = useRef(null);
  const preInput = useRef(null);
  const postInput = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch(apiUrl("/api/status"), { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error("Backend is not responding");
        return response.json();
      })
      .then((data) => setBackend(data.model_loaded ? "online" : "model-unavailable"))
      .catch((reason) => {
        if (reason.name !== "AbortError") setBackend("offline");
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!preFile) { setPrePreview(""); return undefined; }
    const url = URL.createObjectURL(preFile);
    setPrePreview(url);
    return () => URL.revokeObjectURL(url);
  }, [preFile]);

  useEffect(() => {
    if (!postFile) { setPostPreview(""); return undefined; }
    const url = URL.createObjectURL(postFile);
    setPostPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [postFile]);

  const choosePairImage = (candidate, setter) => {
    setMapError("");
    setMapResult(null);
    if (!candidate) return;
    if (!ACCEPTED_TYPES.includes(candidate.type)) {
      setter(null);
      setMapError("Choose a PNG, JPG, or WEBP satellite image for each date.");
      return;
    }
    if (candidate.size > MAX_FILE_SIZE) {
      setter(null);
      setMapError("Each satellite image must be 10 MB or smaller.");
      return;
    }
    setter(candidate);
  };

  const analyzePair = async () => {
    if (!preFile || !postFile) {
      setMapError("Choose both aligned pre-disaster and post-disaster images.");
      return;
    }
    setMapBusy(true);
    setMapError("");
    setMapResult(null);
    try {
      const body = new FormData();
      body.append("pre_image", preFile);
      body.append("post_image", postFile);
      const response = await fetch(apiUrl("/api/segment"), { method: "POST", body });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) throw new Error(data.error || "Damage map could not be generated.");
      setMapResult(data);
    } catch (reason) {
      setMapError(reason.message || "The segmentation service could not be reached.");
    } finally {
      setMapBusy(false);
    }
  };

  const chooseFile = (candidate) => {
    setError("");
    setResult(null);
    if (!candidate) return;
    if (!ACCEPTED_TYPES.includes(candidate.type)) {
      setFile(null);
      setError("Choose a PNG, JPG, or WEBP image.");
      return;
    }
    if (candidate.size > MAX_FILE_SIZE) {
      setFile(null);
      setError("The image must be 10 MB or smaller.");
      return;
    }
    setFile(candidate);
  };

  const onDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    chooseFile(event.dataTransfer.files?.[0]);
  };

  const analyze = async () => {
    if (!file) {
      setError("Select a satellite image crop before running an analysis.");
      return;
    }
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const body = new FormData();
      body.append("image", file);
      const response = await fetch(apiUrl("/api/explain"), { method: "POST", body });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) throw new Error(data.error || "Analysis failed. Check that the backend is running.");
      setResult(data);
    } catch (reason) {
      setError(reason.message || "The backend could not be reached.");
    } finally {
      setBusy(false);
    }
  };

  const confidence = result ? `${(result.confidence * 100).toFixed(1)}%` : "—";
  const backendLabel = {
    checking: "Checking service",
    online: "Model online",
    "model-unavailable": "Model unavailable",
    offline: "API offline",
  }[backend];

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="xBD Monitor home">
          <span className="brand-mark" aria-hidden="true"><span /><span /><span /><span /></span>
          <span><strong>xBD</strong><small>FIELD INTELLIGENCE</small></span>
        </a>
        <nav aria-label="Main navigation">
          <a className="active" href="#overview">Overview</a>
          <a href="#workflow">Workflow</a>
          <a href="#about">About</a>
        </nav>
        <div className={`service-pill ${backend}`} aria-live="polite">
          <span className="status-dot" />{backendLabel}
        </div>
      </header>

      <main id="top">
        <section className="hero" id="overview">
          <div className="hero-copy">
            <p className="eyebrow"><span className="eyebrow-line" /> DISASTER RESPONSE · IMAGE ANALYSIS</p>
            <h1>See damage.<br /><em>Understand impact.</em></h1>
            <p className="hero-description">Analyze building imagery with a trained xBD damage model and inspect the regions that informed its prediction.</p>
            <a className="text-link" href="#workspace">Start an analysis <span aria-hidden="true">↓</span></a>
          </div>
          <div className="hero-art" aria-label="Stylized satellite map with highlighted buildings" role="img">
            <div className="map-grid" />
            <div className="map-road road-one" /><div className="map-road road-two" /><div className="map-road road-three" />
            <div className="map-block block-one" /><div className="map-block block-two" /><div className="map-block block-three" />
            <div className="map-block block-four" /><div className="map-block block-five" /><div className="map-block block-six" />
            <div className="map-ring"><span>MODEL<br />FOCUS</span></div>
            <div className="map-caption"><span className="caption-dot" /> SPATIAL EXPLANATION</div>
          </div>
        </section>

        <section className="workspace map-workspace" id="damage-map">
          <div className="section-heading">
            <div><p className="eyebrow">PIXEL DAMAGE MAP <span className="section-number">PRE + POST</span></p><h2>Compare aligned satellite images</h2></div>
            <p className="section-note">Upload the same scene before and after the disaster. The model predicts xBD building damage classes.</p>
          </div>
          <div className="pair-upload-grid">
            {[["Pre-disaster image", preFile, prePreview, preInput, setPreFile], ["Post-disaster image", postFile, postPreview, postInput, setPostFile]].map(([title, selected, previewImage, inputRef, setter]) => (
              <section className="panel pair-panel" key={title}>
                <div className="panel-head"><div><span className="step-index">{title.startsWith("Pre") ? "01" : "02"}</span><h3>{title}</h3></div><span className="file-limit">PNG · JPG · WEBP</span></div>
                <div className={`pair-preview ${previewImage ? "has-preview" : ""}`}>
                  {previewImage ? <img src={previewImage} alt={`${title} preview`} /> : <span>Select an aligned satellite scene</span>}
                </div>
                <input ref={inputRef} className="sr-only" type="file" accept="image/png,image/jpeg,image/webp" onChange={(event) => choosePairImage(event.target.files?.[0], setter)} aria-label={title} />
                <button className="browse-button" type="button" onClick={() => inputRef.current?.click()}>{selected ? "Choose another" : "Choose image"}</button>
                {selected && <p className="file-meta">{selected.name} · {formatBytes(selected.size)}</p>}
              </section>
            ))}
          </div>
          {mapError && <p className="error-message" role="alert">{mapError}</p>}
          <button className="analyze-button map-analyze" type="button" disabled={mapBusy || !preFile || !postFile || backend === "offline"} onClick={analyzePair}>
            {mapBusy ? <><span className="spinner" />Building damage map…</> : <>Generate pixel damage map <span aria-hidden="true">↗</span></>}
          </button>
          <p className="map-caveat"><strong>Experimental:</strong> this project’s held-out results are still weak for minor and major damage. Treat the map as a visual aid and verify it against the imagery.</p>
          {mapResult && (
            <div className="map-results" aria-live="polite">
              <div className="map-result-images">
                <figure className="visual-card"><div className="visual-frame"><img src={assetUrl(mapResult.damage_map_url)} alt="Predicted damage class map" /></div><figcaption><strong>Predicted damage classes</strong><span>Black is background; class colors are listed below.</span></figcaption></figure>
                <figure className="visual-card"><div className="visual-frame"><img src={assetUrl(mapResult.overlay_url)} alt="Damage map overlaid on post-disaster image" /></div><figcaption><strong>Map over post-disaster image</strong><span>Colors are blended over the uploaded post-disaster scene.</span></figcaption></figure>
              </div>
              <div className="map-legend" aria-label="Damage class legend">
                {mapResult.legend.map((item) => <span key={item.class_id}><i style={{ backgroundColor: item.color }} />{item.name.replaceAll("-", " ")} · {mapResult.class_percentages_of_predicted_building_pixels[item.name].toFixed(1)}%</span>)}
              </div>
            </div>
          )}
        </section>

        <section className="workspace" id="workspace">
          <div className="section-heading" id="workflow">
            <div><p className="eyebrow">ANALYSIS WORKSPACE</p><h2>Upload an image</h2></div>
            <p className="section-note">Single-image classifier for individual crops. Use the paired-image map above for scene-level damage mapping.</p>
          </div>

          <div className="analysis-grid">
            <section className="panel upload-panel" aria-labelledby="upload-heading">
              <div className="panel-head"><div><span className="step-index">01</span><h3 id="upload-heading">Image input</h3></div><span className="file-limit">PNG · JPG · WEBP</span></div>
              <div
                className={`dropzone ${dragging ? "dragging" : ""} ${preview ? "has-preview" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
              >
                {preview ? <img className="upload-preview" src={preview} alt="Preview of selected satellite image" /> : (
                  <div className="empty-upload">
                    <span className="upload-icon" aria-hidden="true"><svg viewBox="0 0 32 32"><path d="M16 21V5m0 0L9.5 11.5M16 5l6.5 6.5M6 20v6h20v-6" /></svg></span>
                    <strong>Drop your image here</strong><span>or browse files on your device</span>
                  </div>
                )}
                <input ref={fileInput} className="sr-only" type="file" accept="image/png,image/jpeg,image/webp" onChange={(event) => chooseFile(event.target.files?.[0])} aria-label="Choose satellite image" />
                <button className="browse-button" type="button" onClick={() => fileInput.current?.click()}>{file ? "Choose another" : "Browse images"}</button>
              </div>
              {file ? <div className="file-meta"><span className="file-check">✓</span><span className="file-name" title={file.name}>{file.name}</span><span>{formatBytes(file.size)}</span></div> : <p className="privacy-note">Images are processed by your connected project API.</p>}
              {error && <p className="error-message" role="alert">{error}</p>}
              <button className="analyze-button" type="button" disabled={busy || backend === "offline" || backend === "model-unavailable"} onClick={analyze}>
                {busy ? <><span className="spinner" />Analyzing image…</> : <>Run damage analysis <span aria-hidden="true">↗</span></>}
              </button>
              <p className="limit-note">Maximum file size 10 MB · Building crops work best</p>
            </section>

            <aside className="panel insight-panel" aria-labelledby="summary-heading">
              <div className="panel-head"><div><span className="step-index">02</span><h3 id="summary-heading">Prediction summary</h3></div><span className="live-tag"><span /> LIVE</span></div>
              {result ? (
                <div className="prediction-result" aria-live="polite">
                  <p className="result-label">PREDICTED DAMAGE CLASS</p>
                  <h4>{result.predicted_class.replaceAll("-", " ")}</h4>
                  <div className="confidence-row"><span>Model confidence</span><strong>{confidence}</strong></div>
                  <div className="confidence-track"><span style={{ width: confidence }} /></div>
                  <p className="result-footnote">Confidence reflects the model’s class score, not certainty about real-world damage.</p>
                </div>
              ) : (
                <div className="waiting-state">
                  <div className="target-icon" aria-hidden="true"><span /><span /><span /></div>
                  <p className="result-label">AWAITING IMAGE</p>
                  <h4>Your analysis<br />will appear here.</h4>
                  <p>Upload a crop to receive a damage class and confidence score.</p>
                </div>
              )}
              <div className="model-details"><div><span>MODEL</span><strong>5-layer CNN</strong></div><div><span>INPUT</span><strong>Building crop</strong></div><div><span>CLASSES</span><strong>4 damage levels</strong></div></div>
            </aside>
          </div>
        </section>

        <section className="about-strip" id="about">
          <div><span className="about-icon">XB</span><div><p className="eyebrow">ABOUT THIS PROTOTYPE</p><h2>From satellite imagery to interpretable signals.</h2></div></div>
          <p>Compare aligned pre- and post-disaster scenes for an experimental pixel damage map. The separate crop classifier and this map have different models and limitations; review predictions against the source imagery.</p>
        </section>
      </main>

      <footer><span> xBD FIELD INTELLIGENCE</span><span>EXPLAINABLE DAMAGE CLASSIFICATION <i /> LOCAL PROJECT</span></footer>
    </div>
  );
}

export default App;
