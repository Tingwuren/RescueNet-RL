// Satellite picture of the real place behind each kind of disaster (Copernicus Sentinel-2, 24 km across).
const FILES = import.meta.glob("../assets/sites/*.webp", { eager: true, query: "?url", import: "default" });
const KINDS = [["debris_flow", /debris|泥石流/], ["rainstorm", /rain|暴雨/], ["typhoon", /typhoon|台风/], ["earthquake", /earthquake|地震/], ["flood", /flood|洪水/]];

export const siteImage = (...hints) => {
  const text = hints.filter(Boolean).join(" ").toLowerCase();
  const kind = KINDS.find(([, test]) => test.test(text))?.[0] || "rainstorm";
  return FILES[`../assets/sites/${kind}.webp`];
};
