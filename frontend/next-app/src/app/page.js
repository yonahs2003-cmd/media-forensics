"use client";

import React, { useState, useEffect, useRef } from "react";
import Sidebar from "../components/Sidebar";
import CanvasOverlay from "../components/CanvasOverlay";
import ForensicGauge from "../components/ForensicGauge";
import EvidenceLedger from "../components/EvidenceLedger";
import Timeline from "../components/Timeline";

const MAX_FILE_SIZE_MB = 25;

// Safe image preview loader
const defaultPreviewSvg = (title, sha) => {
  return `data:image/svg+xml;utf8,${encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"><rect width="400" height="400" fill="#1d232a"/><text x="50%" y="45%" fill="#8b96a3" font-family="monospace" font-weight="bold" font-size="13" text-anchor="middle">${title}</text>${
      sha
        ? `<text x="50%" y="55%" fill="#5c6672" font-family="monospace" font-size="9.5" text-anchor="middle">SHA256: ${sha.slice(0, 16)}...</text>`
        : ""
    }</svg>`
  )}`;
};

export default function Home() {
  const [apiBase, setApiBase] = useState(() => {
    if (typeof window !== "undefined") {
      return (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1") && window.location.port !== "8000"
        ? `http://${window.location.hostname}:8000`
        : (window.location.protocol === "file:" ? "http://127.0.0.1:8000" : window.location.origin);
    }
    return "http://localhost:8000";
  });
  const [caseHistory, setCaseHistory] = useState([]);
  const [uploadedFile, setUploadedFile] = useState(null);
  const [previewSrc, setPreviewSrc] = useState("");
  const [caseId, setCaseId] = useState("—");
  const [caseTime, setCaseTime] = useState("—");
  const [fileMeta, setFileMeta] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [errorType, setErrorType] = useState("network"); // 'network' | 'validation' | 'server'
  const [validationMsg, setValidationMsg] = useState("");
  const [reportData, setReportData] = useState(null);
  const [viewMode, setViewMode] = useState("original"); // 'original' | 'heatmap' | 'fft' | 'sidebyside'
  const [isDragOver, setIsDragOver] = useState(false);
  const [backendOnline, setBackendOnline] = useState(true);

  const fileInputRef = useRef(null);
  const canvasRef = useRef(null);
  const activeViewRef = useRef(viewMode);
  const activeReportRef = useRef(reportData);
  const prevPreviewSrcRef = useRef(previewSrc);
  const lastUploadedFileRef = useRef(null);

  // Sync active view ref
  useEffect(() => {
    activeViewRef.current = viewMode;
  }, [viewMode]);

  // Sync active report ref
  useEffect(() => {
    activeReportRef.current = reportData;
  }, [reportData]);

  // Centralized cleanup for uploaded image blob URLs to prevent memory leaks
  useEffect(() => {
    const prevSrc = prevPreviewSrcRef.current;
    if (prevSrc && prevSrc !== previewSrc && prevSrc.startsWith("blob:")) {
      try {
        URL.revokeObjectURL(prevSrc);
      } catch (e) {
        console.warn("Failed to revoke blob URL:", e);
      }
    }
    prevPreviewSrcRef.current = previewSrc;
  }, [previewSrc]);

  // Cleanup blob URL on unmount
  useEffect(() => {
    return () => {
      const currentSrc = prevPreviewSrcRef.current;
      if (currentSrc && currentSrc.startsWith("blob:")) {
        try {
          URL.revokeObjectURL(currentSrc);
        } catch (e) {
          console.warn("Failed to revoke blob URL on unmount:", e);
        }
      }
    };
  }, []);

  // Initialize API base, load history, and check backend health
  useEffect(() => {
    fetchHistory(apiBase);
    checkBackendHealth(apiBase);
  }, [apiBase]);

  async function checkBackendHealth(host = apiBase) {
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 4000);
      const res = await fetch(`${host}/health`, { signal: controller.signal });
      clearTimeout(timeoutId);
      setBackendOnline(res.ok);
    } catch (err) {
      setBackendOnline(false);
    }
  }

  // Sync canvas draw whenever reportData or viewMode changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = 400;
    canvas.height = 400;
    ctx.clearRect(0, 0, 400, 400);

    if (!reportData) return;

    if (viewMode === "heatmap") {
      renderAIHeatmap(ctx);
    } else if (viewMode === "fft") {
      renderFFTCanvas(ctx);
    } else if (viewMode === "sidebyside") {
      renderELAHeatmap(ctx);
    }
  }, [reportData, viewMode]);

  async function fetchHistory(host = apiBase) {
    try {
      const res = await fetch(`${host}/cases`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setCaseHistory(data);
    } catch (err) {
      console.error("Failed to load history:", err);
    }
  };

  const genCaseId = () => {
    return (
      "MA-" +
      new Date().toISOString().slice(0, 10).replace(/-/g, "") +
      "-" +
      Math.floor(Math.random() * 9000 + 1000)
    );
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length) {
      processFile(e.target.files[0]);
    }
  };

  const processFile = async (file) => {
    setErrorMsg("");
    setValidationMsg("");
    setReportData(null);
    lastUploadedFileRef.current = file;

    // --- Client-side validation ---
    if (!file || file.size === 0) {
      setValidationMsg("Selected file is empty (0 bytes). Please choose a valid image.");
      return;
    }
    const sizeMB = file.size / (1024 * 1024);
    if (sizeMB > MAX_FILE_SIZE_MB) {
      setValidationMsg(
        `File is too large (${sizeMB.toFixed(1)}MB). Maximum allowed size is ${MAX_FILE_SIZE_MB}MB.`
      );
      return;
    }
    const allowedTypes = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
    const ext = file.name?.split(".").pop()?.toLowerCase();
    const allowedExts = ["jpg", "jpeg", "png", "webp", "bmp"];
    if (file.type && !allowedTypes.includes(file.type) && !allowedExts.includes(ext)) {
      setValidationMsg(
        `Unsupported file type "${file.type || ext}". Supported formats: JPG, PNG, WEBP, BMP.`
      );
      return;
    }

    setUploadedFile(file);
    const objectUrl = URL.createObjectURL(file);
    setPreviewSrc(objectUrl);
    setFileMeta(file.name);
    setLoading(true);



    const cid = genCaseId();
    setCaseId(cid);
    setCaseTime(new Date().toLocaleString());

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${apiBase}/analyze/image?case_id=${cid}`, {
        method: "POST",
        body: formData,
      });
      setBackendOnline(true);
      if (!res.ok) {
        const text = await res.text();
        let parsedDetail = text;
        try {
          const jsonErr = JSON.parse(text);
          parsedDetail = jsonErr.detail || text;
        } catch (_) {}
        if (res.status === 400) {
          setErrorType("validation");
          setErrorMsg(`The server rejected this file: ${parsedDetail}`);
        } else if (res.status === 429) {
          setErrorType("server");
          setErrorMsg("Rate limit exceeded. Please wait a moment before submitting another analysis.");
        } else {
          setErrorType("server");
          setErrorMsg(`Server error (HTTP ${res.status}): ${parsedDetail}`);
        }
        return;
      }
      const data = await res.json();
      setReportData(data);
      setCaseId(data.case_id || cid);
      setViewMode("original");
      fetchHistory();
    } catch (err) {
      setBackendOnline(false);
      setErrorType("network");
      setErrorMsg(
        `Could not reach the analysis API (${apiBase}). Make sure the backend server is running ("uvicorn main:app --reload" in /backend). Details: ${err.message}`
      );
    } finally {
      setLoading(false);
    }
  };

  const retryLastUpload = () => {
    if (lastUploadedFileRef.current) {
      processFile(lastUploadedFileRef.current);
    }
  };

  const dismissError = () => {
    setErrorMsg("");
    setValidationMsg("");
  };

  const loadCase = async (id, filename) => {
    setErrorMsg("");
    setLoading(true);
    setReportData(null);
    setViewMode("original");

    try {
      const res = await fetch(`${apiBase}/cases/${id}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      const fileInfo = data.evidence.find((e) => e.finding === "file_info") || {};
      const fname = fileInfo.details?.filename || filename || "historical exhibit";
      const sha = fileInfo.details?.sha256 || "";
      setFileMeta(fname);
      setCaseId(id);

      const exifInfo = data.evidence.find((e) => e.finding === "exif_dump");
      const timestamp = exifInfo?.details?.exif?.DateTimeOriginal || "Available in database";
      setCaseTime(timestamp);

      // Determine extension for local uploads folder retrieval
      const lastDot = fname.lastIndexOf(".");
      const ext = lastDot !== -1 ? fname.slice(lastDot).toLowerCase() : "";

      if (ext) {
        const imgUrl = `${apiBase}/uploads/${id}${ext}`;
        setPreviewSrc(imgUrl);
      } else {
        setPreviewSrc(defaultPreviewSvg(fname, sha));
      }

      setReportData(data);
    } catch (err) {
      setErrorMsg(`Failed to load case ${id}: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const deleteCase = async (e, id, filename) => {
    e.stopPropagation();
    if (!confirm(`Delete case history for "${filename}"?`)) return;

    try {
      const res = await fetch(`${apiBase}/cases/${id}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      if (caseId === id) {
        setReportData(null);
        setCaseId("—");
        setCaseTime("—");
        setFileMeta("");
        setPreviewSrc("");
      }
      fetchHistory();
    } catch (err) {
      alert(`Failed to delete case: ${err.message}`);
    }
  };

  const loadDemoReport = () => {
    setErrorMsg("");
    setPreviewSrc(
      "data:image/svg+xml;utf8," +
        encodeURIComponent(
          `<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"><rect width="400" height="400" fill="#20262e"/><text x="50%" y="50%" fill="#5c6672" font-family="monospace" font-size="14" text-anchor="middle">demo exhibit</text></svg>`
        )
    );
    setFileMeta("demo_exhibit.jpg");
    setCaseId("MA-DEMO-9999");
    setCaseTime(new Date().toLocaleString());
    
    // Set standard demo JSON payload (roadmap §18 & §35 layout)
    const demoPayload = {
      verdict: "likely_ai_generated",
      ai_likelihood: 87,
      confidence: 74,
      editing_likelihood: 22,
      summary:
        "The available evidence leans strongly toward synthetic/AI-generated origin, based on the absence of camera metadata, a smooth high-frequency profile, and a placeholder model score. This conclusion is probabilistic, not a proof.",
      processing_time: 1.842,
      evidence: [
        {
          detector: "ai_model",
          finding: "efficientnet_b0_classification",
          description:
            "EfficientNet-B0 AI classifier score: 0.87 (likely AI-generated). Trained on CIFAKE dataset.",
          severity: "high",
          confidence: 0.74,
          direction: "toward_ai",
          details: {
            ai_probability: 0.87,
            model: "efficientnet_b0",
            gradcam_regions: [
              { label: "Upper-Left", row: 0, col: 0, score: 0.85, severity: "high" },
              { label: "Upper-Center", row: 0, col: 1, score: 0.42, severity: "medium" },
              { label: "Upper-Right", row: 0, col: 2, score: 0.12, severity: "low" },
              { label: "Mid-Left", row: 1, col: 0, score: 0.91, severity: "high" },
              { label: "Mid-Center", row: 1, col: 1, score: 0.73, severity: "high" },
              { label: "Mid-Right", row: 1, col: 2, score: 0.25, severity: "low" },
              { label: "Lower-Left", row: 2, col: 0, score: 0.15, severity: "low" },
              { label: "Lower-Center", row: 2, col: 1, score: 0.08, severity: "low" },
              { label: "Lower-Right", row: 2, col: 2, score: 0.05, severity: "low" },
            ],
            heatmap_available: true,
          },
        },
        {
          detector: "frequency",
          finding: "high_frequency_energy_ratio",
          description:
            "High-frequency spectral energy ratio: 0.021. Unusually smooth relative to typical camera sensor noise — diffusion/GAN generators often produce lower high-frequency content.",
          severity: "medium",
          confidence: 0.65,
          direction: "toward_ai",
          details: { high_freq_ratio: 0.021, fft_spectrum_image: "mock_fft" },
        },
        {
          detector: "frequency",
          finding: "dct_block_statistics",
          description:
            "Mean AC coefficient energy: 2.14, cross-block std: 5.8. Low DCT variance suggests over-smoothing typical of some generative pipelines.",
          severity: "low",
          confidence: 0.5,
          direction: "toward_ai",
          details: { mean_ac_energy: 2.14, block_std: 5.8 },
        },
        {
          detector: "metadata",
          finding: "no_exif",
          description:
            "No EXIF metadata present. Weak, non-diagnostic evidence on its own.",
          severity: "low",
          confidence: 0.35,
          direction: "toward_ai",
          details: {},
        },
        {
          detector: "ela",
          finding: "error_level_hotspots",
          description:
            "3 region(s) show error levels notably higher than the rest of the image (avg z-score 2.1). This CAN indicate localized editing/compositing.",
          severity: "medium",
          confidence: 0.47,
          direction: "toward_ai",
          details: {
            hotspots: [
              { grid_x: 5, grid_y: 1, z_score: 2.8 },
              { grid_x: 2, grid_y: 6, z_score: 1.9 },
              { grid_x: 3, grid_y: 2, z_score: 1.7 },
            ],
            avg_z_score: 2.1,
          },
        },
        {
          detector: "ela",
          finding: "error_level_summary",
          description:
            "Mean error level 4.52, std 3.21, max 18.7 (JPEG q=90 recompression diff).",
          severity: "low",
          confidence: 0.4,
          direction: "neutral",
          details: { mean: 4.52, std: 3.21, max: 18.7 },
        },
        {
          detector: "metadata",
          finding: "file_info",
          description: "JPEG image, 1024x1024, 812004 bytes",
          severity: "low",
          confidence: 1.0,
          direction: "neutral",
          details: {
            format: "JPEG",
            dimensions: "1024x1024",
            size_bytes: 812004,
            sha256: "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4",
          },
        },
        {
          detector: "reverse_image",
          finding: "no_internet_match",
          description:
            "No exact matches found in visual search registry. Note: Visual search databases do not index private, unshared, or newly generated content.",
          severity: "low",
          confidence: 0.7,
          direction: "neutral",
          details: {
            sha256: "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4",
            search_engines: {
              "Google Lens": "https://lens.google.com/",
              "TinEye": "https://tineye.com/",
              "Yandex Images": "https://yandex.com/images/",
            },
            visual_matches: [
              {
                title: "Stock Photo Target - JPEG Artifact Calibration Target",
                link: "https://commons.wikimedia.org/wiki/File:JPEG_example_JPG_RIP_100.jpg",
                source: "Wikimedia Commons",
                thumbnail:
                  "https://upload.wikimedia.org/wikipedia/commons/b/b4/JPEG_example_JPG_RIP_100.jpg",
              },
              {
                title: "Digital Image Forensic Analysis Targets",
                link: "https://example.com/forensic-test-targets",
                source: "Calibration Registry",
                thumbnail:
                  "https://upload.wikimedia.org/wikipedia/commons/3/3f/Fuji_Film_X-T1_calibration.jpg",
              },
            ],
          },
        },
      ],
      timeline: [
        {
          date: new Date().toISOString().slice(0, 10),
          event_type: "analysis_event",
          description: "Image submitted for digital forensic investigation.",
          source: "Forensics Engine",
          link: "#",
        },
        {
          date: "2024-02-18",
          event_type: "earliest_web_publication",
          description:
            "Earliest known visual match discovered on index: 'Stock Photo Target'",
          source: "Visual Search Index",
          link: "https://commons.wikimedia.org/wiki/File:JPEG_example_JPG_RIP_100.jpg",
        },
      ],
    };

    setReportData(demoPayload);
    setViewMode("original");
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  // Canvas drawing engines
  function renderAIHeatmap(ctx) {
    const aiEv = reportData.evidence.find(
      (e) => e.finding === "efficientnet_b0_classification" || e.detector === "ai_model"
    );
    if (!aiEv || !aiEv.details || !aiEv.details.gradcam_regions) {
      ctx.fillStyle = "rgba(217, 99, 91, 0.15)";
      ctx.fillRect(0, 0, 400, 400);
      ctx.fillStyle = "#ff7b72";
      ctx.font = "12px monospace";
      ctx.fillText("Grad-CAM not available for placeholder", 20, 200);
      return;
    }

    const regions = aiEv.details.gradcam_regions;
    const gridRows = 4;
    const gridCols = 4;
    const cellW = 400 / gridCols;
    const cellH = 400 / gridRows;

    for (const r of regions) {
      const score = r.score;
      if (score > 0.05) {
        ctx.fillStyle = `rgba(255, ${Math.round(
          100 * (1 - score) + 255 * score * 0.7
        )}, ${Math.round(150 * (1 - score) * 0.2)}, ${0.15 + score * 0.55})`;
        ctx.fillRect(r.col * cellW, r.row * cellH, cellW, cellH);

        ctx.strokeStyle = `rgba(217, 99, 91, ${0.3 + score * 0.4})`;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(r.col * cellW + 1, r.row * cellH + 1, cellW - 2, cellH - 2);
      } else {
        ctx.fillStyle = "rgba(79, 176, 160, 0.02)";
        ctx.fillRect(r.col * cellW, r.row * cellH, cellW, cellH);
      }
    }
  };

  function renderELAHeatmap(ctx) {
    const hotspotEv = reportData.evidence.find((e) => e.finding === "error_level_hotspots");
    if (!hotspotEv || !hotspotEv.details.hotspots) return;

    const grid = 8;
    const cellW = 400 / grid;
    const cellH = 400 / grid;
    const hotspots = hotspotEv.details.hotspots;

    const zGrid = Array.from({ length: grid }, () => Array(grid).fill(0));
    let maxZ = 0;
    for (const h of hotspots) {
      zGrid[h.grid_y][h.grid_x] = h.z_score;
      maxZ = Math.max(maxZ, h.z_score);
    }

    for (let gy = 0; gy < grid; gy++) {
      for (let gx = 0; gx < grid; gx++) {
        const z = zGrid[gy][gx];
        if (z > 0) {
          const intensity = Math.min(1, z / Math.max(maxZ, 1));
          const r = Math.round(217 + (255 - 217) * intensity);
          const g = Math.round(99 * (1 - intensity * 0.5));
          const b = Math.round(91 * (1 - intensity * 0.7));
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.3 + intensity * 0.5})`;
          ctx.fillRect(gx * cellW, gy * cellH, cellW, cellH);

          ctx.strokeStyle = `rgba(232, 163, 61, ${0.4 + intensity * 0.4})`;
          ctx.lineWidth = 1.5;
          ctx.strokeRect(gx * cellW + 1, gy * cellH + 1, cellW - 2, cellH - 2);
        } else {
          ctx.fillStyle = "rgba(79, 176, 160, 0.05)";
          ctx.fillRect(gx * cellW, gy * cellH, cellW, cellH);
        }
      }
    }
  };

  function renderFFTCanvas(ctx) {
    const freqEv = reportData.evidence.find(
      (e) => e.detector === "frequency" && e.details?.fft_spectrum_image
    );
    if (!freqEv || !freqEv.details.fft_spectrum_image) {
      ctx.fillStyle = "rgba(79, 176, 160, 0.15)";
      ctx.fillRect(0, 0, 400, 400);
      ctx.fillStyle = "#ff7b72";
      ctx.font = "12px monospace";
      ctx.fillText("FFT Spectrum not available", 20, 200);
      return;
    }

    const imgUri = freqEv.details.fft_spectrum_image;

    if (imgUri === "mock_fft") {
      ctx.fillStyle = "#05070a";
      ctx.fillRect(0, 0, 400, 400);

      const grad = ctx.createRadialGradient(200, 200, 1, 200, 200, 60);
      grad.addColorStop(0, "#ffffff");
      grad.addColorStop(0.1, "#81e6d9");
      grad.addColorStop(0.4, "#1d4ed8");
      grad.addColorStop(1, "transparent");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(200, 200, 60, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "rgba(129, 230, 217, 0.15)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(200, 0);
      ctx.lineTo(200, 400);
      ctx.moveTo(0, 200);
      ctx.lineTo(400, 200);
      ctx.stroke();

      ctx.fillStyle = "#8b96a3";
      ctx.font = "10px monospace";
      ctx.fillText("FFT SPECTRUM (SIMULATED DEMO)", 10, 390);
    } else {
      const currentReport = reportData;
      const img = new Image();
      img.onload = () => {
        if (
          activeViewRef.current === "fft" &&
          activeReportRef.current === currentReport
        ) {
          ctx.drawImage(img, 0, 0, 400, 400);
        }
      };
      img.src = imgUri;
    }
  };

  const getVerdictLabel = (verdict) => {
    const verdictLabels = {
      likely_ai_generated: ["LIKELY AI-GENERATED", "tag-ai text-red bg-red/10 border-red/40"],
      likely_authentic: ["LIKELY AUTHENTIC", "tag-real text-teal bg-teal/10 border-teal/40"],
      likely_edited: ["LIKELY EDITED", "tag-edited text-amber bg-amber/10 border-amber/40"],
      inconclusive: ["INCONCLUSIVE", "tag-inconclusive text-muted bg-muted/10 border-muted/40"],
    };
    return verdictLabels[verdict] || ["UNKNOWN", "tag-inconclusive text-muted bg-muted/10 border-muted/40"];
  };



  // Compile metadata details grid
  const renderMetadataGrid = () => {
    if (!reportData) return null;
    const fileInfo = reportData.evidence.find((e) => e.finding === "file_info");
    const exifInfo = reportData.evidence.find((e) => e.finding === "exif_dump");
    const kv = {};

    if (fileInfo && fileInfo.details) {
      Object.assign(kv, {
        Format: fileInfo.details.format,
        Dimensions: fileInfo.details.dimensions,
        Size: `${fileInfo.details.size_bytes} bytes`,
        SHA256: `${(fileInfo.details.sha256 || "").slice(0, 16)}…`,
      });
    }

    if (exifInfo && exifInfo.details && exifInfo.details.exif) {
      const e = exifInfo.details.exif;
      if (e.Make) kv["Camera Make"] = e.Make;
      if (e.Model) kv["Camera Model"] = e.Model;
      if (e.LensModel) kv["Lens"] = e.LensModel;
      if (e.Software) kv["Software"] = e.Software;
      if (e.DateTimeOriginal) kv["Captured"] = e.DateTimeOriginal;
      if (e.ISOSpeedRatings) kv["ISO"] = e.ISOSpeedRatings;
      if (e.ExposureTime) kv["Shutter"] = e.ExposureTime;
      if (e.FNumber) kv["Aperture"] = `f/${e.FNumber}`;
      const hasGPS = Object.keys(exifInfo.details.exif).some((k) => k.startsWith("GPS"));
      kv["GPS"] = hasGPS ? "Present" : "Not available";
    }

    if (Object.keys(kv).length === 0) {
      return <div className="text-dim font-mono text-[12px]">No metadata extracted.</div>;
    }

    return (
      <div className="grid grid-cols-2 gap-x-4 gap-y-2 font-mono text-[12px]">
        {Object.entries(kv).map(([key, val]) => (
          <React.Fragment key={key}>
            <div className="text-dim">{key}</div>
            <div className="text-text break-all">{val}</div>
          </React.Fragment>
        ))}
      </div>
    );
  };

  // Build grid regions z-score bars
  const renderSuspiciousRegionsList = () => {
    if (!reportData) return null;
    const hotspotEv = reportData.evidence.find((e) => e.finding === "error_level_hotspots");
    if (!hotspotEv || !hotspotEv.details?.hotspots) {
      return <div className="text-dim font-mono text-[12px] py-1">No suspicious regions detected.</div>;
    }

    const hotspots = hotspotEv.details.hotspots;
    const grid = 8;
    const regionMap = {};

    for (const h of hotspots) {
      let regionName;
      const yRatio = h.grid_y / grid;
      const xRatio = h.grid_x / grid;
      if (yRatio < 0.25) regionName = "Upper region";
      else if (yRatio < 0.5) regionName = "Upper-mid region";
      else if (yRatio < 0.75) regionName = "Lower-mid region";
      else regionName = "Lower region";

      if (xRatio < 0.33) regionName += " (left)";
      else if (xRatio > 0.66) regionName += " (right)";
      else regionName += " (center)";

      if (!regionMap[regionName]) regionMap[regionName] = [];
      regionMap[regionName].push(h.z_score);
    }

    const sortedRegions = Object.entries(regionMap)
      .map(([name, scores]) => ({ name, score: Math.max(...scores) }))
      .sort((a, b) => b.score - a.score);

    return (
      <div className="flex flex-col gap-2 font-mono text-[12px]">
        {sortedRegions.map(({ name, score }, idx) => {
          const severity = score > 2.5 ? "high" : score > 1.8 ? "medium" : "low";
          const pct = Math.min(100, (score / 4) * 100);
          const colorClass =
            severity === "high"
              ? "bg-red"
              : severity === "medium"
              ? "bg-amber"
              : "bg-dim";
          return (
            <div key={idx} className="flex items-center gap-2">
              <span className="w-[100px] text-muted text-[11px] uppercase tracking-wider overflow-hidden text-ellipsis whitespace-nowrap">
                {name}
              </span>
              <div className="flex-1 h-2 bg-panel-raised rounded-full overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${colorClass}`}
                  style={{ width: `${pct}%` }}
                />
              </div>
              <span className="w-[50px] text-right text-dim text-[11px] uppercase">
                {severity}
              </span>
            </div>
          );
        })}
      </div>
    );
  };

  // Per-detector progress loading component is defined outside Home to prevent component recreation during render.

  return (
    <div className="max-w-[1240px] mx-auto px-6 py-8 pb-20 w-full flex-1 flex flex-col relative z-10">
      {/* Header */}
      <header className="flex justify-between items-end border-b border-hairline/80 pb-5 mb-8 flex-wrap gap-4">
        <div className="flex items-center gap-4">
          <div className="w-[38px] h-[38px] border-2 border-amber rounded-[4px] flex items-center justify-center font-mono font-bold text-amber text-[14px] shrink-0 shadow-[0_0_10px_rgba(232,163,61,0.2)]">
            MA
          </div>
          <div>
            <h1 className="font-cond font-bold text-[24px] leading-none tracking-wide text-text">
              Media Authenticity Engine
            </h1>
            <p className="text-dim text-[11.5px] font-mono mt-1 tracking-wider uppercase">
              Evidence-based image forensics — technical verification workbench
            </p>
          </div>
        </div>
        <div className="font-mono text-[11px] text-dim text-right leading-normal bg-panel-raised/35 px-3 py-1.5 rounded border border-hairline/50">
          CASE ID: <span className="text-muted font-bold">{caseId}</span>
          <span className="mx-2 text-hairline">|</span>
          TIMESTAMP: <span className="text-muted font-bold">{caseTime}</span>
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-[300px_1fr] gap-7 items-start flex-1">
        {/* Case History Sidebar */}
        <Sidebar
          caseHistory={caseHistory}
          caseId={caseId}
          loadCase={loadCase}
          deleteCase={deleteCase}
        />

        {/* Workspace Content */}
        <div className="flex-1 min-w-0">
          {/* Backend connectivity warning */}
          {!backendOnline && !errorMsg && (
            <div className="bg-blue/5 border border-blue/25 text-blue px-4 py-3 rounded-md font-mono text-[12.5px] mb-6 leading-relaxed shadow-sm error-slide-in flex items-start gap-3">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2" className="shrink-0 mt-0.5">
                <circle cx="12" cy="12" r="10" />
                <line x1="12" y1="8" x2="12" y2="12" />
                <line x1="12" y1="16" x2="12.01" y2="16" />
              </svg>
              <div className="flex-1">
                <span className="font-bold uppercase tracking-wider block text-[10px] mb-1">Backend Not Detected</span>
                No response from <span className="text-text font-bold">{apiBase}</span>. Start the backend server or upload will fail.
              </div>
              <button onClick={() => checkBackendHealth()} className="text-[10px] uppercase tracking-wider border border-blue/30 rounded px-2.5 py-1 hover:bg-blue/10 transition shrink-0 font-bold">Retry</button>
            </div>
          )}

          {/* Validation error (amber, dismissable) */}
          {validationMsg && (
            <div className="bg-amber/8 border border-amber/30 text-amber px-4 py-3 rounded-md font-mono text-[12.5px] mb-6 leading-relaxed shadow-sm error-slide-in flex items-start gap-3">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2" className="shrink-0 mt-0.5">
                <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                <line x1="12" y1="9" x2="12" y2="13" />
                <line x1="12" y1="17" x2="12.01" y2="17" />
              </svg>
              <div className="flex-1">
                <span className="font-bold uppercase tracking-wider block text-[10px] mb-1">Validation Error</span>
                {validationMsg}
              </div>
              <button onClick={dismissError} className="text-amber/60 hover:text-amber transition text-lg leading-none font-bold shrink-0" title="Dismiss">×</button>
            </div>
          )}

          {/* System error (red, dismissable + retry) */}
          {errorMsg && (
            <div className={`border text-red px-4 py-3 rounded-md font-mono text-[12.5px] mb-6 leading-relaxed shadow-sm error-slide-in flex items-start gap-3 ${
              errorType === "validation" ? "bg-amber/8 border-amber/30 text-amber" : "bg-red/10 border-red/30"
            }`}>
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2" className="shrink-0 mt-0.5">
                {errorType === "network" ? (
                  <><circle cx="12" cy="12" r="10" /><line x1="4.93" y1="4.93" x2="19.07" y2="19.07" /></>
                ) : errorType === "validation" ? (
                  <><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" /><line x1="12" y1="9" x2="12" y2="13" /><line x1="12" y1="17" x2="12.01" y2="17" /></>
                ) : (
                  <><polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2" /><line x1="12" y1="8" x2="12" y2="12" /><line x1="12" y1="16" x2="12.01" y2="16" /></>
                )}
              </svg>
              <div className="flex-1">
                <span className="font-bold uppercase tracking-wider block text-[10px] mb-1">
                  {errorType === "network" ? "Connection Error" : errorType === "validation" ? "Validation Error" : "Server Error"}
                </span>
                {errorMsg}
              </div>
              <div className="flex items-center gap-2 shrink-0">
                {errorType === "network" && lastUploadedFileRef.current && (
                  <button onClick={retryLastUpload} className="text-[10px] uppercase tracking-wider border border-red/30 rounded px-2.5 py-1 hover:bg-red/10 transition font-bold">Retry</button>
                )}
                <button onClick={dismissError} className="text-red/50 hover:text-red transition text-lg leading-none font-bold" title="Dismiss">×</button>
              </div>
            </div>
          )}

          {/* Upload Dropzone */}
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className={`dropzone border-[1.5px] border-dashed border-hairline rounded-md py-10 px-6 text-center cursor-pointer bg-panel/60 backdrop-blur-md transition-all duration-300 hover:border-amber/60 hover:bg-panel-raised/30 scale-on-hover mb-8 group ${
              isDragOver ? "border-amber bg-panel-raised/60 shadow-[0_0_20px_rgba(232,163,61,0.1)]" : ""
            }`}
          >
            {/* SVG Upload Icon */}
            <div className="w-[50px] h-[50px] rounded-full bg-panel-raised border border-hairline/80 flex items-center justify-center mx-auto mb-4 transition duration-300 group-hover:border-amber/40 group-hover:scale-105 shadow-sm">
              <svg 
                viewBox="0 0 24 24" 
                width="20" 
                height="20" 
                fill="none" 
                stroke="var(--muted)" 
                strokeWidth="2.2"
                className="group-hover:text-amber transition-colors duration-300"
              >
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </div>
            <p className="text-text font-sans font-medium text-[14.5px]">
              Drag and drop your forensic exhibit here, or click to browse
            </p>
            <div className="text-dim font-mono text-[11px] mt-2 tracking-wider uppercase">
              Supports JPG · PNG · WEBP · BMP — max file size <span className="text-muted font-bold">{MAX_FILE_SIZE_MB}MB</span>
            </div>
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileChange}
              accept="image/*"
              className="hidden"
            />
            <div className="flex gap-3 justify-center mt-5 flex-wrap">
              <button
                type="button"
                className="btn btn-premium font-mono text-[11px] font-bold tracking-widest bg-panel-raised border border-hairline rounded-[4px] px-5 py-2.5 cursor-pointer uppercase transition hover:border-amber hover:text-amber text-muted"
                onClick={(e) => {
                  e.stopPropagation();
                  fileInputRef.current?.click();
                }}
              >
                Upload exhibit
              </button>
              <button
                type="button"
                className="btn btn-premium font-mono text-[11px] font-bold tracking-widest bg-panel-raised border border-hairline rounded-[4px] px-5 py-2.5 cursor-pointer uppercase transition hover:border-amber hover:text-amber text-muted"
                onClick={(e) => {
                  e.stopPropagation();
                  loadDemoReport();
                }}
              >
                Load demo database
              </button>
            </div>
          </div>

          {/* Loading widget with per-detector progress */}
          {loading && (
            <LoadingProgress />
          )}

          {/* Forensic Report Display */}
          {reportData && (
            <div className="flex flex-col gap-6">
              {/* Upper Grid: Exhibit preview & Verdict gauge */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <CanvasOverlay
                  previewSrc={previewSrc}
                  canvasRef={canvasRef}
                  viewMode={viewMode}
                  setViewMode={setViewMode}
                  reportData={reportData}
                  fileMeta={fileMeta}
                />
                <ForensicGauge
                  reportData={reportData}
                  getVerdictLabel={getVerdictLabel}
                />
              </div>

              {/* Middle Section: Evidence Ledger */}
              <EvidenceLedger reportData={reportData} />

              {/* Lower Section: Suspicious regions & Metadata detail side-by-side */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="panel bg-panel border border-hairline rounded-md overflow-hidden scale-on-hover">
                  <div className="panel-head font-mono text-[11px] uppercase tracking-widest text-dim px-3.5 py-2.5 border-b border-hairline">
                    <span>Splicing Hotspots</span>
                  </div>
                  <div className="p-5">{renderSuspiciousRegionsList()}</div>
                </div>
                <div className="panel bg-panel border border-hairline rounded-md overflow-hidden scale-on-hover">
                  <div className="panel-head font-mono text-[11px] uppercase tracking-widest text-dim px-3.5 py-2.5 border-b border-hairline">
                    <span>Extracted Metadata</span>
                  </div>
                  <div className="p-5">{renderMetadataGrid()}</div>
                </div>
              </div>

              {/* Chronological Provenance Timeline */}
              <Timeline reportData={reportData} />

              {/* Conclusion Panel */}
              <div className="panel bg-panel border border-hairline rounded-md overflow-hidden scale-on-hover border-l-2 border-l-amber">
                <div className="panel-head font-mono text-[11px] uppercase tracking-widest text-dim px-3.5 py-2.5 border-b border-hairline">
                  <span>Forensic Summary & Conclusion</span>
                </div>
                <div className="p-5">
                  <div className="text-[14px] leading-relaxed text-muted font-sans">
                    {reportData.summary}
                    {Math.round(reportData.editing_likelihood ?? 0) > 30 && (
                      <span className="font-semibold text-amber">
                        {" "}
                        Active editing markers suggest a{" "}
                        {Math.round(reportData.editing_likelihood ?? 0)}% probability of
                        post-processing/splicing modifications.
                      </span>
                    )}
                  </div>
                  <div className="font-mono text-[10px] text-dim mt-4 pt-4 border-t border-hairline tracking-wider leading-relaxed uppercase">
                    Disclaimer: This output is probabilistic, derived from{" "}
                    {reportData.evidence.filter((e) => e.direction !== "neutral").length}{" "}
                    directional features out of {reportData.evidence.length} total. It does not constitute a legal determination or absolute proof.
                  </div>
                </div>
              </div>

              {/* Download Report Button */}
              <div className="flex justify-center gap-4 pt-2">
                <button
                  type="button"
                  className="btn btn-premium font-mono text-[11px] font-bold tracking-widest bg-panel-raised border border-amber/50 rounded-[4px] px-6 py-2.5 cursor-pointer uppercase transition hover:bg-amber/10 hover:border-amber text-amber shadow-[0_0_12px_rgba(232,163,61,0.08)]"
                  onClick={() => {
                    const reportUrl = `${apiBase}/cases/${encodeURIComponent(reportData.case_id)}/report`;
                    window.open(reportUrl, '_blank');
                  }}
                >
                  <span className="inline-flex items-center gap-2">
                    <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="2.2">
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                      <polyline points="7 10 12 15 17 10" />
                      <line x1="12" y1="15" x2="12" y2="3" />
                    </svg>
                    Download Forensic Report
                  </span>
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      <footer className="mt-16 text-center font-mono text-[10px] text-dim uppercase tracking-widest border-t border-hairline/30 pt-6">
        MEDIA AUTHENTICITY ENGINE — FOR TESTING & DEMONSTRATION PURPOSES ONLY · v0.2.0-secure
      </footer>
    </div>
  );
}

// Per-detector progress loading component and modules
const DETECTOR_MODULES = [
  { id: "metadata", label: "Metadata Extraction", icon: "📋" },
  { id: "frequency", label: "Frequency Analysis", icon: "📊" },
  { id: "ela", label: "Error Level Analysis", icon: "🔍" },
  { id: "ai_model", label: "AI Classification", icon: "🧠" },
  { id: "reverse_image", label: "Reverse Image Search", icon: "🌐" },
  { id: "face", label: "Face Forensics", icon: "👤" },
  { id: "noise_residual", label: "Noise Residual", icon: "📡" },
  { id: "jpeg_forensics", label: "JPEG Forensics", icon: "🖼️" },
  { id: "copy_move", label: "Copy-Move Detection", icon: "📋" },
  { id: "lighting", label: "Lighting Analysis", icon: "💡" },
  { id: "prnu", label: "PRNU Fingerprint", icon: "🔬" },
];

const LoadingProgress = () => {
  const [activeIdx, setActiveIdx] = useState(0);
  const [completed, setCompleted] = useState(new Set());

  useEffect(() => {
    const interval = setInterval(() => {
      setActiveIdx((prev) => {
        const next = prev + 1;
        setCompleted((old) => new Set([...old, prev]));
        if (next >= DETECTOR_MODULES.length) {
          clearInterval(interval);
          return prev;
        }
        return next;
      });
    }, 800);
    return () => clearInterval(interval);
  }, []);

  const progress = Math.min(100, ((completed.size) / DETECTOR_MODULES.length) * 100);

  return (
    <div className="bg-panel border border-hairline rounded-md backdrop-blur-md shadow-lg mb-8 overflow-hidden">
      {/* Progress bar */}
      <div className="h-[3px] bg-panel-raised w-full">
        <div
          className="h-full bg-amber transition-all duration-700 ease-out"
          style={{ width: `${progress}%` }}
        />
      </div>

      <div className="px-5 py-6">
        <div className="flex items-center gap-3 mb-4">
          <div className="w-[22px] h-[22px] border-2 border-hairline border-t-amber rounded-full animate-spin" />
          <div className="uppercase tracking-widest font-bold text-text font-mono text-[12px]">
            Analyzing Exhibit Data
          </div>
          <div className="ml-auto font-mono text-[10px] text-dim">
            {completed.size}/{DETECTOR_MODULES.length} modules
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2">
          {DETECTOR_MODULES.map((mod, idx) => {
            const isDone = completed.has(idx);
            const isActive = idx === activeIdx;
            return (
              <div
                key={mod.id}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border font-mono text-[10px] transition-all duration-300 ${
                  isDone
                    ? "border-green-500/30 bg-green-500/5 text-green-400"
                    : isActive
                    ? "border-amber/50 bg-amber/5 text-amber animate-pulse"
                    : "border-hairline/30 bg-panel-raised/30 text-dim/50"
                }`}
              >
                <span className="text-[11px]">
                  {isDone ? "✓" : isActive ? mod.icon : "○"}
                </span>
                <span className="truncate">{mod.label}</span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
