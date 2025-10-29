let detector;
let video;
let canvas;
let ctx;
let animationId;
let isRunning = false;

// Detection parameters
const EAR_THRESHOLD = 0.25;
const DROWSY_TIME_THRESHOLD = 2000; // milliseconds
const PITCH_THRESHOLD = 20; // degrees
const YAW_THRESHOLD = 25; // degrees

// State variables
let drowsyStartTime = null;
let lastAlertType = null;

// Initialize the system when page loads
window.addEventListener('DOMContentLoaded', function() {
    // Get video and canvas elements
    video = document.getElementById('video');
    canvas = document.getElementById('canvas');
    ctx = canvas.getContext('2d');

    // Set up button click handlers
    document.getElementById('startBtn').addEventListener('click', startDetection);
    document.getElementById('stopBtn').addEventListener('click', stopDetection);

    updateStatus('Ready to start');
});

async function startDetection() {
    try {
        updateStatus('Requesting camera access...');
        showDebug('Requesting camera permissions...');
        document.getElementById('startBtn').disabled = true;

        // Make sure browser supports camera access
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            throw new Error('Camera access not supported in this browser');
        }

        // Try to access the webcam
        showDebug('Accessing webcam...');
        
        // Check if we're on mobile for different video settings
        var userAgent = navigator.userAgent.toLowerCase();
        var isMobile = userAgent.includes('android') || userAgent.includes('iphone') || 
                     userAgent.includes('ipad') || userAgent.includes('mobile');
        
        var videoSettings = {
            video: { 
                width: { 
                    min: 320,
                    ideal: isMobile ? 480 : 640,
                    max: isMobile ? 720 : 1280
                },
                height: { 
                    min: 240,
                    ideal: isMobile ? 360 : 480,
                    max: isMobile ? 540 : 720
                },
                facingMode: 'user',
                frameRate: { ideal: isMobile ? 15 : 30 }
            },
            audio: false
        };

        var stream;
        try {
            stream = await navigator.mediaDevices.getUserMedia(videoSettings);
        } catch (err) {
            var errorMsg = 'Camera access error: ' + err.message;
            
            if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
                errorMsg = 'Camera permission denied. Please allow camera access and try again.';
            } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
                errorMsg = 'No camera found. Please connect a camera and try again.';
            } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
                errorMsg = 'Camera is already in use by another application.';
            }
            
            throw new Error(errorMsg);
        }

        showDebug('Camera stream obtained. Initializing video...');
        video.srcObject = stream;
        await new Promise((resolve, reject) => {
            video.onloadedmetadata = () => {
                showDebug(`Video ready: ${video.videoWidth}x${video.videoHeight}`);
                video.play().then(resolve).catch(reject);
            };
            video.onerror = () => reject(new Error('Video loading failed'));
            setTimeout(() => reject(new Error('Video loading timeout')), 10000);
        });

        updateStatus('Loading face detection models...');
        showDebug('Loading face-api.js models...');

        // Load face-api.js models from CDN
        const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';
        
        await Promise.all([
            faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
            faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL)
        ]);
        
        showDebug('Models loaded successfully');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        showDebug(`Canvas set to ${canvas.width}x${canvas.height}`);

        isRunning = true;
        document.getElementById('stopBtn').disabled = false;
        updateStatus('Alert', 'normal');
        showDebug('Starting detection loop...');
        detectFrame();
    } catch (error) {
        console.error('Error starting detection:', error);
        updateStatus('Error: ' + error.message, 'danger');
        showDebug('ERROR: ' + error.message);
        document.getElementById('startBtn').disabled = false;
    }
}

function showDebug(message) {
    const debugInfo = document.getElementById('debugInfo');
    const debugText = document.getElementById('debugText');
    debugInfo.style.display = 'block';
    debugText.textContent = message;
    console.log('DEBUG:', message);
}

function stopDetection() {
    isRunning = false;
    if (animationId) {
        cancelAnimationFrame(animationId);
    }
    if (video.srcObject) {
        video.srcObject.getTracks().forEach(track => track.stop());
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    document.getElementById('startBtn').disabled = false;
    document.getElementById('stopBtn').disabled = true;
    updateStatus('Stopped');
    hideAlert();
    resetMetrics();
}

async function detectFrame() {
    if (!isRunning) return;

    try {
        // Check if video is playing
        if (video.readyState !== video.HAVE_ENOUGH_DATA) {
            showDebug('Waiting for video data...');
            animationId = requestAnimationFrame(detectFrame);
            return;
        }

        // Detect face with landmarks using face-api.js
        const isMobile = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
        const detections = await faceapi
            .detectSingleFace(video, new faceapi.TinyFaceDetectorOptions({
                inputSize: isMobile ? 128 : 224,
                scoreThreshold: isMobile ? 0.4 : 0.5
            }))
            .withFaceLandmarks();

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        if (detections) {
            showDebug(`Face detected! 68 landmarks found`);
            const landmarks = detections.landmarks;

            // Draw face landmarks
            drawFaceLandmarks(landmarks);

            // Calculate EAR using face-api.js landmarks
            const ear = calculateEARFromFaceAPI(landmarks);
            updateEAR(ear);

            // Calculate head pose
            const headPose = calculateHeadPoseFromFaceAPI(landmarks);
            updateHeadPose(headPose);

            // Check for drowsiness
            checkDrowsiness(ear);

            // Check for distraction
            checkDistraction(headPose);

        } else {
            showDebug('No face detected - try moving closer or adjusting lighting');
            updateStatus('No face detected', 'warning');
            hideAlert();
            resetMetrics();
        }
    } catch (error) {
        showDebug('Detection error: ' + error.message);
        console.error('Detection error:', error);
    }

    animationId = requestAnimationFrame(detectFrame);
}

function calculateEARFromFaceAPI(landmarks) {
    var leftEye = landmarks.getLeftEye();
    var rightEye = landmarks.getRightEye();
    
    var leftEAR = calculateEyeEARFromPoints(leftEye);
    var rightEAR = calculateEyeEARFromPoints(rightEye);
    
    // Return average of both eyes
    return (leftEAR + rightEAR) / 2;
}

function calculateEyeEARFromPoints(eyePoints) {
    // Eye points come in this order from face-api.js:
    // 0: outer corner, 1-2: top points, 3: inner corner, 4-5: bottom points
    var outerCorner = eyePoints[0];
    var topOuter = eyePoints[1]; 
    var topInner = eyePoints[2];
    var innerCorner = eyePoints[3];
    var bottomInner = eyePoints[4];
    var bottomOuter = eyePoints[5];

    // Calculate the vertical distances (how tall the eye opening is)
    var verticalDist1 = euclideanDistance(topOuter, bottomOuter);
    var verticalDist2 = euclideanDistance(topInner, bottomInner);

    // Calculate horizontal distance (how wide the eye is)
    var horizontalDist = euclideanDistance(outerCorner, innerCorner);

    // Eye Aspect Ratio formula
    var ear = (verticalDist1 + verticalDist2) / (2.0 * horizontalDist);
    return ear;
}

function euclideanDistance(point1, point2) {
    var deltaX = point1.x - point2.x;
    var deltaY = point1.y - point2.y;
    return Math.sqrt(deltaX * deltaX + deltaY * deltaY);
}

function calculateHeadPoseFromFaceAPI(landmarks) {
    // Get the main facial features
    var nose = landmarks.getNose();
    var leftEye = landmarks.getLeftEye();
    var rightEye = landmarks.getRightEye();
    var mouth = landmarks.getMouth();

    // Find center points of key features
    var noseTip = nose[3]; // The tip of the nose
    var leftEyeCenter = leftEye[3];
    var rightEyeCenter = rightEye[0];
    
    // Calculate where the eyes are centered
    var eyeCenterX = (leftEyeCenter.x + rightEyeCenter.x) / 2;
    var eyeCenterY = (leftEyeCenter.y + rightEyeCenter.y) / 2;
    
    // Find mouth center
    var mouthLeft = mouth[0];
    var mouthRight = mouth[6];
    var mouthCenterX = (mouthLeft.x + mouthRight.x) / 2;
    var mouthCenterY = (mouthLeft.y + mouthRight.y) / 2;

    // Calculate left-right head rotation (yaw)
    var faceWidth = euclideanDistance(leftEyeCenter, rightEyeCenter);
    var noseOffsetX = noseTip.x - eyeCenterX;
    var yaw = (noseOffsetX / faceWidth) * 60;

    // Calculate up-down head rotation (pitch)  
    var faceHeight = Math.abs(eyeCenterY - mouthCenterY);
    var noseOffsetY = noseTip.y - eyeCenterY;
    var pitch = (noseOffsetY / faceHeight) * 40;

    return { 
        pitch: pitch, 
        yaw: yaw 
    };
}

function checkDrowsiness(ear) {
    if (ear < EAR_THRESHOLD) {
        // Start timing if eyes just closed
        if (drowsyStartTime === null) {
            drowsyStartTime = Date.now();
        }
        
        var timeElapsed = Date.now() - drowsyStartTime;
        updateDrowsinessTimer(timeElapsed);

        // Alert if eyes closed too long
        if (timeElapsed >= DROWSY_TIME_THRESHOLD) {
            showAlert('DROWSINESS DETECTED! Eyes closed for too long.', 'drowsy');
            updateStatus('Drowsy', 'danger');
        }
    } else {
        // Eyes are open, reset timer
        drowsyStartTime = null;
        updateDrowsinessTimer(0);
        if (lastAlertType === 'drowsy') {
            hideAlert();
        }
    }
}

function checkDistraction(headPose) {
    var headTurnedTooMuch = Math.abs(headPose.pitch) > PITCH_THRESHOLD || 
                           Math.abs(headPose.yaw) > YAW_THRESHOLD;

    if (headTurnedTooMuch) {
        showAlert('DISTRACTION DETECTED! Please look at the road.', 'distracted');
        if (lastAlertType !== 'drowsy') {
            updateStatus('Distracted', 'warning');
        }
    } else {
        // Head is in good position
        if (lastAlertType === 'distracted') {
            hideAlert();
            if (!drowsyStartTime) {
                updateStatus('Alert', 'normal');
            }
        }
    }
}

function updateEAR(ear) {
    const earValue = document.getElementById('earValue');
    const earFormatted = ear.toFixed(3);
    earValue.textContent = earFormatted;

    // Update eye openness metric (inverse of drowsiness)
    const openness = Math.min(100, Math.max(0, (ear / 0.35) * 100));
    document.getElementById('eyePercent').textContent = Math.round(openness) + '%';
    const eyeBar = document.getElementById('eyeBar');
    eyeBar.style.width = openness + '%';

    if (ear < EAR_THRESHOLD) {
        earValue.className = 'status-value danger';
        eyeBar.style.background = 'var(--color-error)';
    } else if (ear < 0.28) {
        earValue.className = 'status-value warning';
        eyeBar.style.background = 'var(--color-warning)';
    } else {
        earValue.className = 'status-value normal';
        eyeBar.style.background = 'var(--color-primary)';
    }
}

function updateHeadPose(pose) {
    const pitchValue = document.getElementById('pitchValue');
    const yawValue = document.getElementById('yawValue');

    pitchValue.textContent = pose.pitch.toFixed(1) + '°';
    yawValue.textContent = pose.yaw.toFixed(1) + '°';

    // Update pitch stability metric
    const pitchStability = Math.max(0, 100 - (Math.abs(pose.pitch) / PITCH_THRESHOLD) * 100);
    document.getElementById('pitchPercent').textContent = Math.round(pitchStability) + '%';
    const pitchBar = document.getElementById('pitchBar');
    pitchBar.style.width = pitchStability + '%';

    if (Math.abs(pose.pitch) > PITCH_THRESHOLD) {
        pitchValue.className = 'status-value danger';
        pitchBar.style.background = 'var(--color-error)';
    } else if (Math.abs(pose.pitch) > PITCH_THRESHOLD * 0.8) {
        pitchValue.className = 'status-value warning';
        pitchBar.style.background = 'var(--color-warning)';
    } else {
        pitchValue.className = 'status-value normal';
        pitchBar.style.background = 'var(--color-primary)';
    }

    // Update yaw stability metric
    const yawStability = Math.max(0, 100 - (Math.abs(pose.yaw) / YAW_THRESHOLD) * 100);
    document.getElementById('yawPercent').textContent = Math.round(yawStability) + '%';
    const yawBar = document.getElementById('yawBar');
    yawBar.style.width = yawStability + '%';

    if (Math.abs(pose.yaw) > YAW_THRESHOLD) {
        yawValue.className = 'status-value danger';
        yawBar.style.background = 'var(--color-error)';
    } else if (Math.abs(pose.yaw) > YAW_THRESHOLD * 0.8) {
        yawValue.className = 'status-value warning';
        yawBar.style.background = 'var(--color-warning)';
    } else {
        yawValue.className = 'status-value normal';
        yawBar.style.background = 'var(--color-primary)';
    }
}

function updateDrowsinessTimer(elapsedTime) {
    const seconds = (elapsedTime / 1000).toFixed(1);
    document.getElementById('timerValue').textContent = seconds + 's';

    const progress = Math.min(100, (elapsedTime / DROWSY_TIME_THRESHOLD) * 100);
    const timerBar = document.getElementById('timerBar');
    timerBar.style.width = progress + '%';

    if (progress >= 100) {
        timerBar.style.background = 'var(--color-error)';
    } else if (progress > 50) {
        timerBar.style.background = 'var(--color-warning)';
    } else {
        timerBar.style.background = 'var(--color-primary)';
    }
}

function showAlert(message, type) {
    const alertBox = document.getElementById('alertBox');
    alertBox.textContent = message;
    alertBox.className = `alert-box ${type} show`;
    lastAlertType = type;

    // Play alert sound (using Web Audio API)
    playAlertSound();
}

function hideAlert() {
    const alertBox = document.getElementById('alertBox');
    alertBox.className = 'alert-box';
    lastAlertType = null;
}

function playAlertSound() {
    try {
        const audioContext = new (window.AudioContext || window.webkitAudioContext)();
        
        // Resume context for mobile browsers
        if (audioContext.state === 'suspended') {
            audioContext.resume();
        }
        
        const oscillator = audioContext.createOscillator();
        const gainNode = audioContext.createGain();

        oscillator.connect(gainNode);
        gainNode.connect(audioContext.destination);

        oscillator.frequency.value = 800;
        oscillator.type = 'sine';

        gainNode.gain.setValueAtTime(0.2, audioContext.currentTime);
        gainNode.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.3);

        oscillator.start(audioContext.currentTime);
        oscillator.stop(audioContext.currentTime + 0.3);
        
        // Add vibration for mobile devices
        if ('vibrate' in navigator) {
            navigator.vibrate([200, 100, 200]);
        }
    } catch (e) {
        console.log('Audio not supported');
        
        // Fallback vibration for mobile
        if ('vibrate' in navigator) {
            navigator.vibrate([300, 100, 300]);
        }
    }
}

function updateStatus(text, type = 'normal') {
    const statusText = document.getElementById('statusText');
    statusText.textContent = text;
    statusText.className = `status-value ${type}`;
}

function resetMetrics() {
    document.getElementById('earValue').textContent = '-';
    document.getElementById('pitchValue').textContent = '-';
    document.getElementById('yawValue').textContent = '-';
    document.getElementById('eyePercent').textContent = '0%';
    document.getElementById('pitchPercent').textContent = '0%';
    document.getElementById('yawPercent').textContent = '0%';
    document.getElementById('timerValue').textContent = '0.0s';
    document.getElementById('eyeBar').style.width = '0%';
    document.getElementById('pitchBar').style.width = '0%';
    document.getElementById('yawBar').style.width = '0%';
    document.getElementById('timerBar').style.width = '0%';
    drowsyStartTime = null;
}

function drawFaceLandmarks(landmarks) {
    // Draw all landmarks in teal
    ctx.fillStyle = 'rgba(50, 184, 198, 0.8)';
    landmarks.positions.forEach(point => {
        ctx.beginPath();
        ctx.arc(point.x, point.y, 1.5, 0, 2 * Math.PI);
        ctx.fill();
    });

    // Highlight eyes in red
    ctx.fillStyle = 'rgba(255, 84, 89, 0.9)';
    ctx.strokeStyle = 'rgba(255, 84, 89, 0.7)';
    ctx.lineWidth = 2;
    
    const leftEye = landmarks.getLeftEye();
    const rightEye = landmarks.getRightEye();
    
    // Draw left eye
    leftEye.forEach(point => {
        ctx.beginPath();
        ctx.arc(point.x, point.y, 2.5, 0, 2 * Math.PI);
        ctx.fill();
    });
    
    // Draw right eye
    rightEye.forEach(point => {
        ctx.beginPath();
        ctx.arc(point.x, point.y, 2.5, 0, 2 * Math.PI);
        ctx.fill();
    });

    // Draw eye contours
    drawContour(leftEye);
    drawContour(rightEye);
}

function drawContour(points) {
    ctx.beginPath();
    points.forEach((point, i) => {
        if (i === 0) {
            ctx.moveTo(point.x, point.y);
        } else {
            ctx.lineTo(point.x, point.y);
        }
    });
    ctx.closePath();
    ctx.stroke();
}
