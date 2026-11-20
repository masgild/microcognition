// Use the same weight files on localhost and at the Pages repository subpath.
const options = new URLSearchParams(location.search);
const weights = options.get("weights");
export const packedVersion = weights === "int2-v1" ? "v1" : "v2";
export const packedWeights = weights !== "original";
export const preferWebGPU = options.get("gpu") !== "webgl";
export const int2Root = new URL(`int2-${packedVersion}/`, document.baseURI).href.replace(/\/$/, "");
