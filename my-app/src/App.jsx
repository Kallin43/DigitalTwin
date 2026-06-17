import { useEffect, useRef, useState } from "react";
import "./App.css";
import { Eye, Activity, Timer } from "lucide-react";
import {
  FaceLandmarker,
  FilesetResolver
} from "@mediapipe/tasks-vision";
// import axios from "axios";

// const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
// const API = `${BACKEND_URL}/api`;

const LEFT_EYE = [
  33, 160, 158, 133, 153, 144
];

const RIGHT_EYE = [
  362, 385, 387, 263, 373, 380
];

function distance(a, b) {
  return Math.sqrt(
    Math.pow(a.x - b.x, 2) +
    Math.pow(a.y - b.y, 2)
  );
}

function getEAR(landmarks, eye) {

  const p1 = landmarks[eye[0]];
  const p2 = landmarks[eye[1]];
  const p3 = landmarks[eye[2]];
  const p4 = landmarks[eye[3]];
  const p5 = landmarks[eye[4]];
  const p6 = landmarks[eye[5]];

  const vertical1 =
    distance(p2, p6);

  const vertical2 =
    distance(p3, p5);

  const horizontal =
    distance(p1, p4);

  return (
    (vertical1 + vertical2) /
    (2 * horizontal)
  );
}

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [isScanning, setIsScanning] = useState(false);
  const [status, setStatus] = useState("neutral");
  const [blinkCount, setBlinkCount] = useState(0);
  const [sessionTime, setSessionTime] = useState(0);
  const [cameraError, setCameraError] = useState("");
  const intervalRef = useRef(null);
  const timerRef = useRef(null);
  const faceLandmarkerRef = useRef(null);
  const earHistoryRef = useRef([]);
  const blinkFramesRef = useRef(0);
  const blinkTimestampsRef = useRef([]);
  const [confidence, setConfidence] =
    useState(0);

  useEffect(() => {

    if (!isScanning) return;

    const featureTimer =
      setInterval(() => {
        calculateFeatures();
      }, 15000);

    return () =>
      clearInterval(featureTimer);

  }, [isScanning]);

  useEffect(() => {
    if (isScanning && timerRef.current === null) {
      timerRef.current = setInterval(() => {
        setSessionTime((prev) => prev + 1);
      }, 1000);
    } else if (!isScanning && timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isScanning]);

  useEffect(() => {

    async function loadFaceMesh() {

      const vision =
        await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
        );

      faceLandmarkerRef.current =
        await FaceLandmarker.createFromOptions(
          vision,
          {
            baseOptions: {
              modelAssetPath:
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
            },
            runningMode: "VIDEO",
            numFaces: 1
          }
        );
    }
    loadFaceMesh();
  }, []);

  const startCamera = async () => {
    try {

      const stream =
        await navigator.mediaDevices.getUserMedia({
          video: {
            width: 1280,
            height: 720
          }
        });

      setIsScanning(true);

      setTimeout(() => {

        if (videoRef.current) {

          videoRef.current.srcObject = stream;

          videoRef.current.onloadeddata = () => {

            console.log("VIDEO READY");

            startDetection();
          };
        }

      }, 500);

      setCameraError("");

    } catch (err) {

      console.error(err);

      setCameraError(
        "Camera access denied."
      );
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach((track) => track.stop());
      videoRef.current.srcObject = null;
    }
    setIsScanning(false);
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    setSessionTime(0);
  };

  const captureFrame = () => {
    if (videoRef.current && canvasRef.current) {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0);
      return canvas.toDataURL("image/jpeg", 0.8);
    }
    return null;
  };


  const startDetection = () => {
    console.log("START DETECTION CALLED");
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
    }

    intervalRef.current = setInterval(() => {

      if (!faceLandmarkerRef.current) {
        console.log("FaceMesh not loaded");
        return;
      }

      if (!videoRef.current) {
        console.log("Video not ready");
        return;
      }
      // console.log(
      //   "FaceMesh:",
      //   !!faceLandmarkerRef.current
      // );

      // console.log(
      //   "Video:",
      //   !!videoRef.current
      // );

      // console.log(
      //   "Video dimensions:",
      //   videoRef.current.videoWidth,
      //   videoRef.current.videoHeight
      // );

      // console.log("INTERVAL RUNNING");

      const results =
        faceLandmarkerRef.current.detectForVideo(
          videoRef.current,
          performance.now()
        );

      // console.log(results);

      if (
        !results.faceLandmarks ||
        results.faceLandmarks.length === 0
      ) {
        console.log("No face detected");
        return;
      }
      const landmarks =
        results.faceLandmarks[0];
      const leftEAR =
        getEAR(landmarks, LEFT_EYE);
      const rightEAR =
        getEAR(landmarks, RIGHT_EYE);
      const ear =
        (leftEAR + rightEAR) / 2;
      // console.log("EAR:", ear);
      earHistoryRef.current.push(ear);
      if (
        earHistoryRef.current.length > 500
      ) {
        earHistoryRef.current.shift();
      }
      if (ear < 0.25) {
        blinkFramesRef.current++;
      } else {
        if (blinkFramesRef.current >= 1) {
          setBlinkCount(prev => prev + 1);
          blinkTimestampsRef.current.push(
            Date.now()
          );
          console.log(
            "BLINK DETECTED"
          );
        }
        blinkFramesRef.current = 0;
      }
    }, 100);
  };

  const formatTime = (seconds) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
  };

  const getStatusColor = () => {
    switch (status) {
      case "focused":
        return "#E4E4E7";
      case "neutral":
        return "#A1A1AA";
      case "fatigued":
        return "#71717A";
      default:
        return "#A1A1AA";
    }
  };

  const calculateFeatures =
    async () => {
      const ears =
        earHistoryRef.current;
      if (
        ears.length === 0
      ) return;
      const avgEAR =
        ears.reduce(
          (a, b) => a + b,
          0
        ) / ears.length;
      const variance =
        ears.reduce(
          (sum, x) =>
            sum +
            Math.pow(
              x - avgEAR,
              2
            ),
          0
        ) / ears.length;
      const blinkRate =
        blinkTimestampsRef.current
          .length * 4;
      const adjustedEAR = avgEAR * 2;
      const adjustedVariance = variance * 100;
      console.log(
        "Blink Rate:",
        blinkRate
      );

      console.log(
        "Average EAR:",
        avgEAR
      );

      console.log(
        "Variance:",
        variance
      );
      try {

        const response =
          await fetch(
            "https://digitaltwin-mi4f.onrender.com/predict" +
            `?blink_rate=${blinkRate}` +
            `&avg_ear=${adjustedEAR}` +
            `&ear_variance=${adjustedVariance}`,
            {
              method: "POST"
            }
          );

        const result =
          await response.json();

        console.log(result);

        setStatus(
          result.prediction.toLowerCase()
        );

        setConfidence(
          result.confidence
        );

      } catch (error) {

        console.error(
          "API Error:",
          error
        );

      }
      earHistoryRef.current = [];
      blinkTimestampsRef.current = [];
    }

  const getStatusBg = () => {
    switch (status) {
      case "focused":
        return "rgba(228, 228, 231, 0.05)";
      case "neutral":
        return "rgba(161, 161, 170, 0.05)";
      case "fatigued":
        return "rgba(113, 113, 122, 0.05)";
      default:
        return "rgba(161, 161, 170, 0.05)";
    }
  };

  return (
    <div className="min-h-screen bg-[#050505] text-white font-mono">
      {/* Header */}
      <header className="border-b border-zinc-800 bg-[#0A0A0A]/70 backdrop-blur-md">
        <div className="px-6 py-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <img
              src="https://static.prod-images.emergentagent.com/jobs/c8c253c2-2bbd-4034-89e7-66785b4cb90f/images/8561bbbe74540d32e42a2469f5ef7ffcc5064960e1ddabc8b5c1999fa2b1c3a7.png"
              alt="Eye Scan Logo"
              style={{
                width: "50px",
                height: "50px"
              }}
            />
            <h1 className="text-xl font-heading font-bold tracking-tight">EYE FATIGUE DETECTION</h1>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 rounded-full bg-zinc-400 animate-pulse"></div>

            <div className="flex flex-col">
              <span className="text-xs uppercase tracking-[0.2em] text-zinc-500">
                SYSTEM ACTIVE
              </span>

              <span className="text-xs text-zinc-500">
                Built and Developed by Noel Kallingal
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Grid */}
      <main className="p-1 grid grid-cols-1 lg:grid-cols-12 gap-1 min-h-[calc(100vh-73px)]">
        {/* Camera Feed - Large */}
        <div className="lg:col-span-8 lg:row-span-2 bg-[#0A0A0A] border border-zinc-800 relative" data-testid="camera-feed-container">
          {!isScanning && (
            <div
              className="absolute inset-0 flex flex-col items-center justify-center z-20"
              style={{
                backgroundImage: 'url(https://static.prod-images.emergentagent.com/jobs/c8c253c2-2bbd-4034-89e7-66785b4cb90f/images/f177309bb3461284334d6789c3ebd314a1e7d9f732d56fda3ea6a2e38f8fb782.png)',
                backgroundSize: 'cover',
                backgroundPosition: 'center'
              }}
            >
              <div className="bg-[#0A0A0A]/90 p-8 border border-zinc-800">
                <Eye size={64} className="mx-auto mb-4 text-zinc-400" strokeWidth={1.5} />
                <button
                  data-testid="start-scan-btn"
                  onClick={startCamera}
                  className="px-8 py-3 bg-zinc-700 text-white font-bold uppercase tracking-wider hover:bg-zinc-600 transition-colors"
                >
                  INITIATE SCAN
                </button>
                {cameraError && (
                  <p className="mt-4 text-zinc-400 text-sm text-center">{cameraError}</p>
                )}
              </div>
            </div>
          )}

          {isScanning && (
            <>
              <video
                ref={videoRef}
                autoPlay
                playsInline
                className="w-full h-full object-cover"
              />
              {/* Scanning Overlays */}
              <div className="scanline"></div>
              <div className="corner-bracket corner-tl"></div>
              <div className="corner-bracket corner-tr"></div>
              <div className="corner-bracket corner-bl"></div>
              <div className="corner-bracket corner-br"></div>

              {/* Stop Button */}
              <button
                data-testid="stop-scan-btn"
                onClick={stopCamera}
                className="absolute top-4 right-4 px-4 py-2 bg-zinc-700 text-white font-bold uppercase text-sm tracking-wider hover:bg-zinc-600 transition-colors z-20"
              >
                TERMINATE
              </button>
            </>
          )}
          <canvas ref={canvasRef} style={{ display: "none" }} />
        </div>

        {/* Status Indicator */}
        <div
          className="lg:col-span-4 bg-[#0A0A0A] border border-zinc-800 p-6 flex flex-col justify-center items-center"
          style={{
            backgroundColor: getStatusBg(),
            borderColor: getStatusColor() + '40'
          }}
          data-testid="fatigue-status-badge"
        >
          <span className="text-xs uppercase tracking-[0.2em] font-bold text-zinc-500 mb-2">CURRENT STATUS</span>
          <h2
            className="text-5xl font-heading font-bold tracking-tighter uppercase"
            style={{ color: getStatusColor() }}
          >
            {status}
          </h2>
          <div
            className="w-24 h-1 mt-4"
            style={{ backgroundColor: getStatusColor() }}
          ></div>
        </div>

        {/* Telemetry Cards */}
        <div className="lg:col-span-2 bg-[#0A0A0A] border border-zinc-800 p-6">
          <div className="flex items-center gap-2 mb-4">
            <Activity size={24} className="text-zinc-400" strokeWidth={2} />
            <span className="text-xs uppercase tracking-[0.2em] font-bold text-zinc-500">BLINK RATE</span>
          </div>
          <div className="text-5xl font-bold tracking-tighter text-white" data-testid="blink-count">{blinkCount}</div>
          <div className="text-xs text-zinc-500 mt-1">TOTAL BLINKS</div>
        </div>

        <div className="lg:col-span-2 bg-[#0A0A0A] border border-zinc-800 p-6">
          <div className="flex items-center gap-2 mb-4">
            <Timer size={24} className="text-zinc-400" strokeWidth={2} />
            <span className="text-xs uppercase tracking-[0.2em] font-bold text-zinc-500">SESSION</span>
          </div>
          <div className="text-5xl font-bold tracking-tighter text-white" data-testid="session-time">{formatTime(sessionTime)}</div>
          <div className="text-xs text-zinc-500 mt-1">ELAPSED TIME</div>
        </div>
      </main>
    </div>
  );
}

export default App;