// Use the same int2-v2 weight files on localhost and at the Pages repository subpath.
const options = new URLSearchParams(location.search);
export const preferWebGPU = options.get("gpu") !== "webgl";
export const int2Root = new URL("int2-v2/", document.baseURI).href.replace(/\/$/, "");
