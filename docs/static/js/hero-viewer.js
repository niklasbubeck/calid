// Interactive hero viewer: a CaLID-upsampled cine heart rendered with NiiVue.
(async () => {
  const canvas = document.getElementById("heart-canvas");
  if (!canvas) return;
  const fallback = document.getElementById("heart-fallback");
  const controls = document.querySelector(".hero-viewer-controls");
  const label = document.getElementById("frame-label");
  const playButton = document.getElementById("frame-play");

  const showFallback = () => {
    canvas.hidden = true;
    fallback.hidden = false;
  };
  if (!window.niivue) {
    showFallback();
    return;
  }

  const { Niivue, SLICE_TYPE, SHOW_RENDER, MULTIPLANAR_TYPE } = window.niivue;
  const nv = new Niivue({
    backColor: [0, 0, 0, 1],
    crosshairColor: [0.93, 0.27, 0.15, 1],
    crosshairWidth: 0.3,
    isColorbar: false,
    dragAndDropEnabled: false,
    multiplanarShowRender: SHOW_RENDER.ALWAYS,
    multiplanarLayout: MULTIPLANAR_TYPE.GRID,
  });

  try {
    await nv.attachToCanvas(canvas);
    nv.setSliceType(SLICE_TYPE.MULTIPLANAR);
    await nv.loadVolumes([{ url: "./assets/heart_4d.nii.gz", colormap: "gray", cal_min: -1, cal_max: 0.6 }]);
    nv.setVolumeRenderIllumination(0.6);
  } catch (err) {
    console.error("Heart viewer could not be initialised:", err);
    showFallback();
    return;
  }

  const volume = nv.volumes[0];
  const frameCount = volume.nFrame4D || 1;
  let frame = 0;
  let timer = null;
  let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const showFrame = (next) => {
    frame = (next + frameCount) % frameCount;
    nv.setFrame4D(volume.id, frame);
    label.textContent = `${frame + 1} / ${frameCount}`;
  };

  const updateTimer = (visible = true) => {
    clearInterval(timer);
    timer = playing && visible && frameCount > 1 ? setInterval(() => showFrame(frame + 1), 90) : null;
  };

  const setPlaying = (on) => {
    playing = on;
    playButton.innerHTML = `<i class="fas fa-${on ? "pause" : "play"}"></i>`;
    playButton.setAttribute("aria-label", on ? "Pause" : "Play");
    updateTimer();
  };

  document.getElementById("frame-prev").addEventListener("click", () => {
    setPlaying(false);
    showFrame(frame - 1);
  });
  document.getElementById("frame-next").addEventListener("click", () => {
    setPlaying(false);
    showFrame(frame + 1);
  });
  playButton.addEventListener("click", () => setPlaying(!playing));

  // Only animate while the viewer is on screen.
  new IntersectionObserver(([entry]) => updateTimer(entry.isIntersecting)).observe(canvas);

  showFrame(0);
  controls.hidden = frameCount <= 1;
  setPlaying(playing);
})();
