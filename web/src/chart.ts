/** Charts, drawn with TradingView's Lightweight Charts (Apache-2.0). Its logo on each chart
 * is the attribution its licence asks for; the About page carries its notice too. */

import {
  AreaSeries,
  ColorType,
  LineSeries,
  LineStyle,
  PriceScaleMode,
  createChart,
  createSeriesMarkers,
  type AutoscaleInfo,
  type IChartApi,
  type SeriesMarker,
  type Time,
} from "lightweight-charts";

import { h } from "./dom";
import { monthsBefore, type Day, type Point } from "./market";

function palette() {
  const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  return dark
    ? { text: "#c9d1d9", grid: "#21262d", line: "#58a6ff", fill: "rgba(88, 166, 255, 0.15)" }
    : { text: "#1f2328", grid: "#eaeef2", line: "#0969da", fill: "rgba(9, 105, 218, 0.12)" };
}

function chart(container: HTMLElement): IChartApi {
  const colours = palette();
  return createChart(container, {
    autoSize: true,
    layout: {
      background: { type: ColorType.Solid, color: "rgba(0, 0, 0, 0)" },
      textColor: colours.text,
      attributionLogo: true,
    },
    grid: { vertLines: { visible: false }, horzLines: { color: colours.grid } },
    rightPriceScale: { borderVisible: false },
    timeScale: { borderVisible: false },
    handleScroll: { vertTouchDrag: false },
  });
}

/** Runs ``then`` once the chart has a width. A chart is made before its page is on screen, and
 * fitting a range to a chart with no width squeezes the data against its right edge. */
function whenSized(api: IChartApi, then: () => void): void {
  const timeScale = api.timeScale();
  if (timeScale.width() > 0) {
    then();
    return;
  }
  const element = api.chartElement();
  const sized = (width: number) => {
    if (width <= 0) return;
    timeScale.unsubscribeSizeChange(sized);
    // by the next frame the chart may be gone, if you have moved to another page
    requestAnimationFrame(() => {
      if (element.isConnected) then();
    });
  };
  timeScale.subscribeSizeChange(sized);
}

export interface Marker {
  readonly session: Day;
  readonly text: string;
  readonly kind: "buy" | "sell";
}

export interface Level {
  readonly price: number;
  readonly title: string;
  readonly kind: "stop" | "target";
}

export interface Drawn {
  readonly element: HTMLElement;
  readonly dispose: () => void;
}

const RANGES = [
  ["3M", 3],
  ["1Y", 12],
  ["5Y", 60],
  ["All", null],
] as const;

/** NVDA's closes in today's shares, with buttons for the period shown. */
export function priceChart(points: readonly Point[], markers: readonly Marker[], levels: readonly Level[]): Drawn {
  const box = h("div", { class: "chart", "data-testid": "price-chart" });
  const buttons = h("div", { class: "ranges", role: "group", "aria-label": "Period" });
  const element = h("div", {}, buttons, box);
  const api = chart(box);
  const colours = palette();
  const series = api.addSeries(AreaSeries, {
    lineColor: colours.line,
    topColor: colours.fill,
    bottomColor: "rgba(0, 0, 0, 0)",
    lineWidth: 2,
    priceFormat: { type: "price", precision: 2, minMove: 0.01 },
  });
  series.setData(points.map((p) => ({ time: p.session as Time, value: p.value })));
  const marks: SeriesMarker<Time>[] = [...markers]
    .sort((a, b) => (a.session < b.session ? -1 : a.session > b.session ? 1 : 0))
    .map(
      (m): SeriesMarker<Time> => ({
        time: m.session as Time,
        position: m.kind === "buy" ? "belowBar" : "aboveBar",
        shape: m.kind === "buy" ? "arrowUp" : "arrowDown",
        color: m.kind === "buy" ? "#1a7f37" : "#cf222e",
        text: m.text,
      }),
    );
  createSeriesMarkers(series, marks);
  for (const level of levels) {
    series.createPriceLine({
      price: level.price,
      color: level.kind === "stop" ? "#cf222e" : "#1a7f37",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      axisLabelVisible: true,
      title: level.title,
    });
  }
  const last = points.at(-1)?.session;
  const show = (months: number | null, button: HTMLButtonElement) => {
    for (const b of buttons.children) b.setAttribute("aria-pressed", String(b === button));
    api.priceScale("right").applyOptions({
      mode: months === null || months > 12 ? PriceScaleMode.Logarithmic : PriceScaleMode.Normal,
    });
    if (months === null || last === undefined) {
      api.timeScale().fitContent();
    } else {
      api.timeScale().setVisibleRange({ from: monthsBefore(last, months) as Time, to: last as Time });
    }
  };
  for (const [label, months] of RANGES) {
    const button = h("button", { type: "button", "aria-pressed": "false" }, label);
    button.addEventListener("click", () => show(months, button));
    buttons.append(button);
  }
  const year = buttons.children[1];
  if (year instanceof HTMLButtonElement) whenSized(api, () => show(12, year));
  return { element, dispose: () => api.remove() };
}

export interface BaseRate {
  readonly rate: number; // how often it happened, as a fraction
  readonly title: string; // the line's label, such as "since 1999"
}

/** The weekly forecasts from the ledger, as percentages, with the historical frequency. The
 * scale starts at 0% and takes in the frequency, so small changes don't look large. */
export function forecastChart(points: readonly Point[], base: BaseRate | null): Drawn {
  const box = h("div", { class: "chart small", "data-testid": "forecast-chart" });
  const api = chart(box);
  const colours = palette();
  const series = api.addSeries(LineSeries, {
    color: colours.line,
    lineWidth: 2,
    priceLineVisible: false, // the scale still shows the latest; the only dotted line is the base rate
    priceFormat: { type: "custom", formatter: (x: number) => `${x.toFixed(0)}%`, minMove: 1 },
    autoscaleInfoProvider: (fitted: () => AutoscaleInfo | null): AutoscaleInfo | null => {
      const info = fitted();
      const range = info?.priceRange;
      if (info === null || range === null || range === undefined) return info;
      const top = Math.max(range.maxValue, base === null ? 0 : base.rate * 100);
      return { ...info, priceRange: { minValue: 0, maxValue: top } };
    },
  });
  series.setData(points.map((p) => ({ time: p.session as Time, value: p.value * 100 })));
  if (base !== null) {
    series.createPriceLine({
      price: base.rate * 100,
      color: colours.text,
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      axisLabelVisible: true,
      title: base.title,
    });
  }
  whenSized(api, () => api.timeScale().fitContent());
  return { element: box, dispose: () => api.remove() };
}
