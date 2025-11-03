(async function () {
    // 迁移自 C++ 版本的帧处理与检测逻辑
    // 从 settings 读取参数：fps、targetFrames、tolFrames、peakWindowFrames、pressEDelayMs
    const S = (typeof settings !== 'undefined') ? settings : {};
    const FPS = Number.parseFloat(S.fps) || 60;
    const TARGET_FRAMES = Number.parseInt(S.targetFrames) || 120;
    const TOL_FRAMES = Number.parseInt(S.tolFrames) || 10;
    const PEAK_WINDOW_FRAMES = Number.parseInt(S.peakWindowFrames) || 20;
    const PRESS_E_DELAY_MS = Number.parseInt(S.pressEDelayMs) || 0;

    const FRAME_DELAY_MS = Math.max(1, Math.floor(1000 / FPS));
    const MAX_BUF = 400; // 与 C++ 对齐的缓冲长度

    // 以真实时间（秒）为准，所有间隔以秒为单位，帧参数通过 FPS 换算
    const TARGET_SEC = TARGET_FRAMES / FPS;           // e.g. 120 帧 -> 2.0 秒 (当 FPS=60)
    const TOL_SEC = TOL_FRAMES / FPS;                 // e.g. ±10 帧 -> ±0.1667 秒 (当 FPS=60)
    const PEAK_WINDOW_SEC = PEAK_WINDOW_FRAMES / FPS; // e.g. 20 帧 -> 0.3333 秒 (当 FPS=60)
    // 过期时间：给一个合理的缓冲（TARGET+TOL+PEAK_WINDOW 再+5帧裕量）
    const EXPIRE_SEC = (TARGET_FRAMES + TOL_FRAMES + PEAK_WINDOW_FRAMES + 5) / FPS;

    // ROI 位置：与 C++ 保持一致 (x=1263, y=430, w=50, h=160)
    const ROI = { x: 1263, y: 430, w: 50, h: 160 };

    // 检测缓存与状态
    /** @type {{idx:number, blue:number, green:number, red:number, white:number}[]} */
    const statsBuf = [];
    /** @type {{t0_idx:number, t0_time:number, rb_found:boolean, t2_idx:number, t2_time:number, peakWhite:number, peakIdx:number}[]} */
    const candidates = [];
    /** @type {Map<number, number>} */
    const markedFrames = new Map(); // key: 峰值帧 idx, value: 峰值发生时间（秒）

    let frameIndex = 0;
    const startMs = Date.now();

    function asScalarChannels(s) {
        // 兼容 Scalar/数组两种可能的返回结构
        if (!s) return [0, 0, 0, 0];
        if (Array.isArray(s)) return [s[0] || 0, s[1] || 0, s[2] || 0, s[3] || 0];
        const b = s.Val0 ?? s.Item0 ?? s[0] ?? 0;
        const g = s.Val1 ?? s.Item1 ?? s[1] ?? 0;
        const r = s.Val2 ?? s.Item2 ?? s[2] ?? 0;
        const a = s.Val3 ?? s.Item3 ?? s[3] ?? 0;
        return [b, g, r, a];
    }

    function applyTriangleMasks(roiMat) {
        // 使用 OpenCvSharp.Cv2.FillConvexPoly 在 ROI 上绘制并填充直角三角形遮罩（涂黑）
        const Cv2 = OpenCvSharp?.Cv2;
        const Point = OpenCvSharp?.Point;
        const Scalar = OpenCvSharp?.Scalar;
        const LineTypes = OpenCvSharp?.LineTypes;
        if (!Cv2 || !Point || !Scalar || !LineTypes) {
            log.warn("OpenCvSharp 画多边形 API 不可用，跳过遮罩绘制");
            return;
        }

        // 四个直角三角形 + 两个中间小三角形（与当前 C++ 文件保持一致）
        const black = new Scalar(0, 0, 0);
        const AA = LineTypes.AntiAlias ?? 16;

        // 左上: (0,0)-(25,0)-(0,50)
        Cv2.FillConvexPoly(roiMat, [new Point(0, 0), new Point(25, 0), new Point(0, 50)], black, AA);
        // 左中: (0,55)-(20,75)-(0,95)
        Cv2.FillConvexPoly(roiMat, [new Point(0, 55), new Point(20, 75), new Point(0, 95)], black, AA);
        // 左下: (0,159)-(25,159)-(0,100)
        Cv2.FillConvexPoly(roiMat, [new Point(0, 159), new Point(25, 159), new Point(0, 100)], black, AA);

        // 右上: (49,0)-(25,0)-(49,50)
        Cv2.FillConvexPoly(roiMat, [new Point(49, 0), new Point(25, 0), new Point(49, 50)], black, AA);
        // 右中: (49,55)-(30,75)-(49,95)
        Cv2.FillConvexPoly(roiMat, [new Point(49, 55), new Point(30, 75), new Point(49, 95)], black, AA);
        // 右下: (49,159)-(25,159)-(49,100)
        Cv2.FillConvexPoly(roiMat, [new Point(49, 159), new Point(25, 159), new Point(49, 100)], black, AA);
    }

    function processCandidates(cur_time, red, blue, white) {
            // 所有窗口均以秒为单位

        for (const c of candidates) {
            if (!c.rb_found) {
                // 超过 t0 + EXPIRE_SEC 仍未满足红蓝条件则跳过（待清理）
                if (cur_time > c.t0_time + EXPIRE_SEC) continue;
                // 时间窗口内检测 R>100 且 B<50
                if (cur_time >= c.t0_time + TARGET_SEC - TOL_SEC && cur_time <= c.t0_time + TARGET_SEC + TOL_SEC) {
                    if (red > 100.0 && blue < 50.0) {
                        c.rb_found = true;
                        c.t2_idx = frameIndex;
                        c.t2_time = cur_time;
                        c.peakWhite = white;
                        c.peakIdx = frameIndex;
                        log.info("候选 t0_idx {0} 在 t2_idx {1} (t2_time {2}s) 满足红/蓝条件 R={3}, B={4}", c.t0_idx, c.t2_idx, c.t2_time.toFixed(3), red.toFixed(1), blue.toFixed(1));
                    }
                }
            } else {
                // 直接将“上一帧”标记为峰值帧。
                if (statsBuf.length >= 2) {
                    const n = statsBuf.length;
                    const prev = statsBuf[n - 2];
                    const curS = statsBuf[n - 1];
                    if (prev.white > 100.0 && curS.white < prev.white) {
                        markedFrames.set(prev.idx, prev.time); // 记录峰值帧的时间
                        log.info("标记峰值帧 idx {0}, time {1}s, 白峰值 {2}", prev.idx, prev.time.toFixed(3), prev.white.toFixed(2));
                        // 该候选完成，标记失效，等待清理
                        c.t0_idx = -1;
                        continue;
                    }
                }
                // 防泄漏保护：若超过总过期时间仍未检测到峰值，则丢弃该候选
                if (cur_time > c.t0_time + EXPIRE_SEC) {
                    c.t0_idx = -1;
                }
            }
        }

        // 清理过期候选
        for (let i = candidates.length - 1; i >= 0; --i) {
            if (candidates[i].t0_idx < 0) candidates.splice(i, 1);
        }
    }

    try {
        // 主循环：持续读取游戏帧
        while (true) {
            if (globalThis._stop === true) {
                log.info("检测被外部请求停止");
                break;
            }

            frameIndex += 1;

            const captureRegion = captureGameRegion();
            /** @type {any} */ let roiRegion = null;
            try {
                roiRegion = captureRegion.DeriveCrop(ROI.x, ROI.y, ROI.w, ROI.h);
                const roiMat = roiRegion.SrcMat; // Mat

                // 应用三角形遮罩（涂黑）
                try { applyTriangleMasks(roiMat); } catch (e) { log.warn("遮罩绘制异常: {0}", e?.message || e); }

                // 计算 ROI 平均颜色 (BGR)
                let blue = 0, green = 0, red = 0, white = 0;
                try {
                    const s = OpenCvSharp?.Cv2?.Mean ? OpenCvSharp.Cv2.Mean(roiMat) : null;
                    const [b, g, r] = asScalarChannels(s);
                    blue = b; green = g; red = r; white = (b + g + r) / 3.0;
                } catch (e) {
                    log.warn("计算均值失败，将使用 0 值: {0}", e?.message || e);
                }

                // 入队统计（包含当前帧时间，单位：秒）
                const cur_time = (Date.now() - startMs) / 1000.0;
                statsBuf.push({ idx: frameIndex, time: cur_time, blue, green, red, white });
                if (statsBuf.length > MAX_BUF) statsBuf.shift();

                // 谷值检测（使用最近三帧）
                if (statsBuf.length >= 3) {
                    const n = statsBuf.length;
                    const prev2 = statsBuf[n - 3];
                    const prev = statsBuf[n - 2];
                    const cur = statsBuf[n - 1];
                    if (prev.white < prev2.white && prev.white < cur.white && prev.white < 50.0) {
                                    candidates.push({
                                        t0_idx: prev.idx,
                                        t0_time: prev.time,
                            rb_found: false,
                            t2_idx: -1,
                            t2_time: 0.0,
                            peakWhite: 0.0,
                            peakIdx: -1
                        });
                        log.info("检测到谷值候选 t0_idx {0}, t0_time {1}s, 白 {2}", prev.idx, prev.time.toFixed(3), prev.white.toFixed(2));
                    }
                }

                // 处理候选窗口（按秒）
                processCandidates(cur_time, red, blue, white);

                // 在检测到峰值帧后，按配置的延时触发一次按键
                if (markedFrames.size > 0) {
                    for (const [idx, peakTime] of markedFrames) {
                        try {
                            const remainingMs = PRESS_E_DELAY_MS - (cur_time - peakTime) * 1000;
                            if (remainingMs > 1) {
                                await sleep(remainingMs);
                            }
                            keyPress("VK_E");
                        } catch (_) {}
                        // 触发一次后删除记录，避免重复触发
                        markedFrames.clear();
                        break; // 每次循环最多处理一个事件，避免长时间阻塞
                    }
                }
            } finally {
                // 释放资源，避免内存泄漏
                try { if (roiRegion) roiRegion.Dispose(); } catch (_) {}
                try { captureRegion.Dispose(); } catch (_) {}
            }

            await sleep(FRAME_DELAY_MS);
        }
    } catch (err) {
        log.error("主循环异常: {0}", err?.message || err);
    }
})();