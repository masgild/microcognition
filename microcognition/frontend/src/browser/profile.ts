// The same build and relative model URLs work at localhost and a Pages project subpath.
const options = new URLSearchParams(location.search);
export const packedWeights = options.get("weights") === "int2";
export const preferWebGPU = options.get("gpu") !== "webgl";
export const int2Root = new URL("int2-v1/", document.baseURI).href.replace(/\/$/, "");
