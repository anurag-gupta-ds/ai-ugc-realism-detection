// ============================================
// Config
// ============================================
const API_URL = "http://127.0.0.1:8000/predict";
const MAX_FILE_SIZE_MB = 100;

const STAGES = [
  "Uploading video...",
  "Extracting frames...",
  "Analyzing facial and body movement...",
  "Calculating realism score...",
];

// ============================================
// Elements
// ============================================
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const dropzoneContent = document.getElementById("dropzoneContent");
const fileSelected = document.getElementById("fileSelected");
const fileNameEl = document.getElementById("fileName");
const fileSizeEl = document.getElementById("fileSize");
const clearBtn = document.getElementById("clearBtn");
const analyzeBtn = document.getElementById("analyzeBtn");

const uploadCard = document.getElementById("uploadCard");
const processingCard = document.getElementById("processingCard");
const resultsCard = document.getElementById("resultsCard");
const errorCard = document.getElementById("errorCard");

const processingText = document.getElementById("processingText");
const progressFill = document.getElementById("progressFill");

const scoreValue = document.getElementById("scoreValue");
const ringFill = document.getElementById("ringFill");
const faceRate = document.getElementById("faceRate");
const poseRate = document.getElementById("poseRate");
const frameCount = document.getElementById("frameCount");

const errorText = document.getElementById("errorText");
const tryAgainBtn = document.getElementById("tryAgainBtn");
const analyzeAnotherBtn = document.getElementById("analyzeAnotherBtn");

let selectedFile = null;
let stageInterval = null;

// ============================================
// File selection (click + drag-drop)
// ============================================
dropzone.addEventListener("click", () => {
  if (!fileSelected.hidden) return; // don't reopen picker if a file is already chosen
  fileInput.click();
});

fileInput.addEventListener("change", (e) => {
  if (e.target.files.length) handleFile(e.target.files[0]);
});

["dragover", "dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => e.preventDefault());
});

dropzone.addEventListener("dragover", () => dropzone.classList.add("dragover"));
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});

function handleFile(file) {
  const validTypes = ["video/mp4", "video/quicktime", "video/webm"];
  if (!validTypes.includes(file.type)) {
    showError("Please upload a valid video file (MP4, MOV, or WEBM).");
    return;
  }
  const sizeMB = file.size / (1024 * 1024);
  if (sizeMB > MAX_FILE_SIZE_MB) {
    showError(`File is too large (${sizeMB.toFixed(1)} MB). Max allowed is ${MAX_FILE_SIZE_MB} MB.`);
    return;
  }

  selectedFile = file;
  fileNameEl.textContent = file.name;
  fileSizeEl.textContent = `${sizeMB.toFixed(1)} MB`;

  dropzoneContent.hidden = true;
  fileSelected.hidden = false;
  analyzeBtn.disabled = false;
}

clearBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  resetUpload();
});

function resetUpload() {
  selectedFile = null;
  fileInput.value = "";
  dropzoneContent.hidden = false;
  fileSelected.hidden = true;
  analyzeBtn.disabled = true;
}

// ============================================
// Analyze
// ============================================
analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  await runAnalysis(selectedFile);
});

tryAgainBtn.addEventListener("click", () => {
  errorCard.hidden = true;
  uploadCard.hidden = false;
});

analyzeAnotherBtn.addEventListener("click", () => {
  resetUpload();
  resultsCard.hidden = true;
  uploadCard.hidden = false;
});

async function runAnalysis(file) {
  uploadCard.hidden = true;
  errorCard.hidden = true;
  resultsCard.hidden = true;
  processingCard.hidden = false;

  startStagedMessages();

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      body: formData,
    });

    stopStagedMessages();

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || "The server couldn't process this video.");
    }

    const data = await response.json();
    showResults(data);

  } catch (err) {
    stopStagedMessages();
    showError(
      err.message === "Failed to fetch"
        ? "Couldn't reach the server. Make sure the backend is running."
        : err.message
    );
  }
}

// ============================================
// Staged loading messages
// ============================================
function startStagedMessages() {
  let i = 0;
  processingText.textContent = STAGES[0];
  progressFill.style.width = "15%";

  stageInterval = setInterval(() => {
    i++;
    if (i < STAGES.length) {
      processingText.style.opacity = 0;
      setTimeout(() => {
        processingText.textContent = STAGES[i];
        processingText.style.opacity = 1;
        progressFill.style.width = `${15 + i * 25}%`;
      }, 250);
    }
  }, 1800);
}

function stopStagedMessages() {
  clearInterval(stageInterval);
  progressFill.style.width = "100%";
}

// ============================================
// Results display
// ============================================
function showResults(data) {
  processingCard.hidden = true;
  resultsCard.hidden = false;

  const score = data.realism_score;
  const circumference = 2 * Math.PI * 78; // matches r=78 in the SVG

  // color the ring based on score range
  let color = "#f87171"; // low
  if (score >= 4) color = "#34d399";       // high
  else if (score >= 2.5) color = "#fbbf24"; // mid

  ringFill.style.stroke = color;
  scoreValue.style.color = color;

  // animate the count-up and the ring fill
  let current = 0;
  const target = score;
  const duration = 900;
  const startTime = performance.now();

  function animate(now) {
    const progress = Math.min((now - startTime) / duration, 1);
    current = target * progress;
    scoreValue.textContent = current.toFixed(2);
    const offset = circumference - (current / 5) * circumference;
    ringFill.style.strokeDashoffset = offset;
    if (progress < 1) requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);

  faceRate.textContent = `${(data.face_detection_rate * 100).toFixed(0)}%`;
  poseRate.textContent = `${(data.pose_detection_rate * 100).toFixed(0)}%`;
  frameCount.textContent = data.total_frames_analyzed;
}

// ============================================
// Error display
// ============================================
function showError(message) {
  uploadCard.hidden = true;
  processingCard.hidden = true;
  resultsCard.hidden = true;
  errorCard.hidden = false;
  errorText.textContent = message;
}