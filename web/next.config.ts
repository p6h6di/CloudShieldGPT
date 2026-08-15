import path from "node:path";
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Pin the workspace root: a stray lockfile in $HOME otherwise makes Turbopack
  // guess the home directory as the project root.
  turbopack: { root: path.join(__dirname) },
  // The console is routinely opened on 127.0.0.1 (and from other machines on
  // the LAN during a demo); without this the dev server 403s its own chunks.
  allowedDevOrigins: ["127.0.0.1", "localhost", "192.168.1.42"],
  // The console is often demoed full-screen; the dev overlay badge sits on top
  // of the rail's replay meter.
  devIndicators: false,
};

export default nextConfig;
