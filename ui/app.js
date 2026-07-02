const state = {
  summary: null,
  forecastAsImage: false,
};

const formatNumber = (value, digits = 2) =>
  Number(value).toLocaleString("vi-VN", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Không tải được dữ liệu: ${url}`);
  }
  return response.json();
}

function drawLineChart(canvas, series, options) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const cssWidth = canvas.clientWidth || canvas.width;
  const cssHeight = Math.max(260, Math.round(cssWidth * 0.42));
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const padding = { top: 22, right: 24, bottom: 42, left: 58 };
  const plotWidth = cssWidth - padding.left - padding.right;
  const plotHeight = cssHeight - padding.top - padding.bottom;
  const values = series.flatMap((item) => item.points.map((point) => point.y));
  const minValue = Math.min(...values);
  const maxValue = Math.max(...values);
  const span = Math.max(maxValue - minValue, 1);
  const minY = minValue - span * 0.08;
  const maxY = maxValue + span * 0.08;
  const maxPoints = Math.max(...series.map((item) => item.points.length));

  const x = (index) => padding.left + (index / Math.max(maxPoints - 1, 1)) * plotWidth;
  const y = (value) => padding.top + ((maxY - value) / (maxY - minY)) * plotHeight;

  ctx.strokeStyle = "#d8e0dd";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#60706d";
  ctx.font = "12px Segoe UI, Arial";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (let i = 0; i <= 4; i += 1) {
    const value = minY + ((maxY - minY) / 4) * i;
    const yy = y(value);
    ctx.beginPath();
    ctx.moveTo(padding.left, yy);
    ctx.lineTo(cssWidth - padding.right, yy);
    ctx.stroke();
    ctx.fillText(formatNumber(value, 1), padding.left - 10, yy);
  }

  series.forEach((item) => {
    ctx.strokeStyle = item.color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    item.points.forEach((point, index) => {
      const xx = x(index);
      const yy = y(point.y);
      if (index === 0) ctx.moveTo(xx, yy);
      else ctx.lineTo(xx, yy);
    });
    ctx.stroke();
  });

  const labels = options.labels || [];
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillStyle = "#60706d";
  const labelIndexes = [0, Math.floor((maxPoints - 1) / 2), maxPoints - 1];
  labelIndexes.forEach((index) => {
    if (labels[index]) {
      ctx.fillText(labels[index], x(index), cssHeight - 28);
    }
  });

  let legendX = padding.left;
  series.forEach((item) => {
    ctx.fillStyle = item.color;
    ctx.fillRect(legendX, 12, 18, 3);
    ctx.fillStyle = "#17201f";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(item.name, legendX + 24, 13);
    legendX += ctx.measureText(item.name).width + 68;
  });
}

function renderStats(dataset) {
  const stats = [
    ["Số dòng dữ liệu", dataset.rows.toLocaleString("vi-VN")],
    ["Mực nước thấp nhất", `${formatNumber(dataset.minLevel)} m`],
    ["Mực nước cao nhất", `${formatNumber(dataset.maxLevel)} m`],
    ["Lượng mưa TB", `${formatNumber(dataset.avgRainfall)} mm`],
  ];
  document.getElementById("stats").innerHTML = stats
    .map(([label, value]) => `<article class="stat"><span>${label}</span><strong>${value}</strong></article>`)
    .join("");
}

function renderMetricTable(metrics) {
  document.getElementById("metrics-table").innerHTML = metrics
    .map(
      (row) => `
        <tr>
          <td>${row.model}</td>
          <td>${row.horizon}</td>
          <td>${formatNumber(row.mae, 4)}</td>
          <td>${formatNumber(row.rmse, 4)}</td>
          <td>${formatNumber(row.r2, 4)}</td>
        </tr>
      `,
    )
    .join("");
}

function fillSelects(summary) {
  const modelSelect = document.getElementById("model-select");
  const horizonSelect = document.getElementById("horizon-select");
  modelSelect.innerHTML = summary.models.map((model) => `<option value="${model}">${model}</option>`).join("");
  horizonSelect.innerHTML = summary.horizons.map((h) => `<option value="${h}">${h} ngày</option>`).join("");
  modelSelect.value = "Hybrid";
  horizonSelect.value = "14";
}

async function updateForecast() {
  const model = document.getElementById("model-select").value;
  const horizon = document.getElementById("horizon-select").value;
  const data = await getJson(`/api/forecast?model=${encodeURIComponent(model)}&horizon=${horizon}`);
  document.getElementById("chart-title").textContent = `${model} - horizon ${horizon} ngày`;
  document.getElementById("mae").textContent = formatNumber(data.metric.mae, 4);
  document.getElementById("rmse").textContent = formatNumber(data.metric.rmse, 4);
  document.getElementById("r2").textContent = formatNumber(data.metric.r2, 4);

  const canvas = document.getElementById("forecast-chart");
  const image = document.getElementById("plot-image");
  image.src = `/api/plot/${encodeURIComponent(model)}`;
  image.hidden = !state.forecastAsImage;
  canvas.hidden = state.forecastAsImage;

  if (!state.forecastAsImage) {
    drawLineChart(
      canvas,
      [
        { name: "Thực tế", color: "#0f8b8d", points: data.rows.map((row) => ({ y: row.actual })) },
        { name: "Dự báo", color: "#c8553d", points: data.rows.map((row) => ({ y: row.predicted })) },
      ],
      { labels: data.rows.map((row) => row.date) },
    );
  }
}

async function renderHistory() {
  const rows = await getJson("/api/observations?limit=365");
  drawLineChart(
    document.getElementById("history-chart"),
    [
      { name: "Mực nước", color: "#3d8b53", points: rows.map((row) => ({ y: row.level })) },
      { name: "Nhiệt độ", color: "#f4b942", points: rows.map((row) => ({ y: row.temperature })) },
    ],
    { labels: rows.map((row) => row.date) },
  );
}

async function init() {
  state.summary = await getJson("/api/summary");
  const { dataset, bestH14 } = state.summary;
  document.getElementById("data-range").textContent = `${dataset.startDate} đến ${dataset.endDate}`;
  document.getElementById("best-model").textContent = bestH14 ? bestH14.model : "--";
  document.getElementById("best-score").textContent = bestH14 ? `RMSE ${formatNumber(bestH14.rmse, 4)}` : "RMSE --";
  renderStats(dataset);
  renderMetricTable(state.summary.metrics);
  fillSelects(state.summary);
  await Promise.all([updateForecast(), renderHistory()]);
}

document.getElementById("model-select").addEventListener("change", updateForecast);
document.getElementById("horizon-select").addEventListener("change", updateForecast);
document.getElementById("toggle-source").addEventListener("click", () => {
  state.forecastAsImage = !state.forecastAsImage;
  document.getElementById("toggle-source").textContent = state.forecastAsImage ? "Xem chart UI" : "Xem ảnh gốc";
  updateForecast();
});

window.addEventListener("resize", () => {
  updateForecast();
  renderHistory();
});

init().catch((error) => {
  document.body.innerHTML = `<main class="chart-panel"><h1>Lỗi tải giao diện</h1><p>${error.message}</p></main>`;
});
