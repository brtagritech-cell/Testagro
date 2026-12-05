/**
 * OCR & Image Processing Service for Weighing Scales & APMC Mandi Slips
 * Extracts weights from digital scale screens or printed weighing receipts (slips).
 * Supports single bag digital scales as well as multi-column dot-matrix/thermal print receipts.
 */

export const MIN_BAG_WEIGHT_KG = 15;
export const MAX_BAG_WEIGHT_KG = 70;

export interface OcrExtractionResult {
  primaryWeight: string; // Formatted weight, e.g. "30.500"
  candidates: string[];  // All candidate weights detected
  allWeights: string[];  // Multiple weights detected in serial order (1, 2, 3... N)
  totalBagsDetected?: number; // Total bags if printed on receipt (e.g. 20)
  reportedGrossWeight?: number; // Reported gross wt on receipt (e.g. 909.600)
  reportedNetWeight?: number; // Reported net wt on receipt
  calculatedGrossWeight?: number; // Sum of all extracted bag weights
  rawText: string;       // Raw detected text
  isReceiptSlip: boolean; // True if multi-bag receipt structure was recognized
  error?: string;        // Explicit OCR error or empty-text diagnostic message
}

/**
 * Resizes and compresses an image to an optimized JPEG data URL (~80KB-140KB)
 * for fast database storage and low bandwidth while preserving high-contrast digit readability.
 */
export async function compressImage(
  source: string | Blob | File,
  maxDimension = 1600,
  quality = 0.85
): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';

    const handleLoad = () => {
      let { width, height } = img;
      if (width > maxDimension || height > maxDimension) {
        if (width > height) {
          height = Math.round((height * maxDimension) / width);
          width = maxDimension;
        } else {
          width = Math.round((width * maxDimension) / height);
          height = maxDimension;
        }
      }

      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        reject(new Error('Failed to get canvas 2d context'));
        return;
      }

      ctx.drawImage(img, 0, 0, width, height);
      const dataUrl = canvas.toDataURL('image/jpeg', quality);
      resolve(dataUrl);
    };

    img.onload = handleLoad;
    img.onerror = (err) => reject(err);

    if (typeof source === 'string') {
      img.src = source;
    } else {
      const reader = new FileReader();
      reader.onload = (e) => {
        img.src = e.target?.result as string;
      };
      reader.onerror = (err) => reject(err);
      reader.readAsDataURL(source);
    }
  });
}

/**
 * Preprocesses an image in the browser for maximum OCR legibility on dot-matrix / thermal slips:
 * - Upscales small/narrow photos so characters are crisp for Tesseract
 * - Adds white margin padding so edge rows aren't clipped
 * - Applies gentle grayscale contrast enhancement and outputs lossless PNG
 */
export async function preprocessImageForOcr(imageDataUrl: string): Promise<string> {
  if (typeof document === 'undefined' || typeof Image === 'undefined') {
    return imageDataUrl;
  }

  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';

    img.onload = () => {
      try {
        const srcW = img.naturalWidth || img.width;
        const srcH = img.naturalHeight || img.height;
        if (!srcW || !srcH) {
          resolve(imageDataUrl);
          return;
        }

        // Upscale narrow receipt photos (e.g. 472px wide) so dot-matrix glyphs are ~2x sharper
        const targetMinWidth = 1100;
        const maxOutDim = 2400;
        let scale = srcW < targetMinWidth ? Math.min(2.4, targetMinWidth / srcW) : 1;
        if (Math.max(srcW, srcH) * scale > maxOutDim) {
          scale = maxOutDim / Math.max(srcW, srcH);
        }

        const drawW = Math.round(srcW * scale);
        const drawH = Math.round(srcH * scale);
        const pad = 32;

        const canvas = document.createElement('canvas');
        canvas.width = drawW + pad * 2;
        canvas.height = drawH + pad * 2;
        const ctx = canvas.getContext('2d');
        if (!ctx) {
          resolve(imageDataUrl);
          return;
        }

        // White border prevents edge clipping and eliminates black letterbox distraction at borders
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(img, pad, pad, drawW, drawH);

        // Gentle grayscale contrast stretch while preserving anti-aliased dot-matrix strokes
        const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const d = imgData.data;
        const contrast = 1.35;
        for (let i = 0; i < d.length; i += 4) {
          const gray = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
          let enhanced = (gray - 128) * contrast + 128;
          if (enhanced < 0) enhanced = 0;
          else if (enhanced > 255) enhanced = 255;
          d[i] = enhanced;
          d[i + 1] = enhanced;
          d[i + 2] = enhanced;
        }
        ctx.putImageData(imgData, 0, 0);

        resolve(canvas.toDataURL('image/png'));
      } catch {
        resolve(imageDataUrl);
      }
    };

    img.onerror = () => resolve(imageDataUrl);
    img.src = imageDataUrl;
  });
}

/**
 * Normalizes common OCR misreadings of digits and decimal spacing,
 * especially for dot-matrix/thermal print receipts and 7-segment displays.
 */
export function cleanOcrText(raw: string): string {
  let text = raw.replace(/\r\n/g, '\n').replace(/\r/g, '\n');

  // Replace typical OCR letter-to-number confusions strictly within numeric tokens (never bridging across spaces)
  text = text.replace(/\b[oO][lI|]\b/g, '01');
  text = text.replace(/\b([0-2])[lI|]\b/g, '$11');
  text = text.replace(/(\d)[oO](\d)/g, '$10$2').replace(/(\d)[oO](\d)/g, '$10$2');
  text = text.replace(/(\d)[oO]\b/g, '$10');
  text = text.replace(/\b[oO](\d)/g, '0$1');
  text = text.replace(/(\d)[sS]\b/g, '$15');
  text = text.replace(/(\d)[sS](\d)/g, '$15$2');
  text = text.replace(/(\d)[bB]\b/g, '$18');
  text = text.replace(/(\d)[bB](\d)/g, '$18$2');
  text = text.replace(/(\d)[lI|](\d)/g, '$11$2');
  // Turn standalone column-separator pipes between numbers ("01 | 42.100") into whitespace
  text = text.replace(/(\d)\s+[|]\s+(\d)/g, '$1 $2');

  // Commas between digits are often decimal points on thermal receipts: "30,500" -> "30.500"
  text = text.replace(/(\d+),(\d+)/g, '$1.$2');

  // Collapse spaces around decimal points without corrupting serials like "01. 42.100":
  // 1) Space before dot: "42 .100" or "42 . 100" -> "42.100"
  text = text.replace(/(\d{2,5})\s+\.(\d{1,3})(?!\s*\.)/g, '$1.$2');
  text = text.replace(/(\d{2,5})\s*\.\s+(\d{3})(?!\d)/g, '$1.$2');
  // 2) Dot + space + 1-2 digits when not followed by another dot (e.g. "42. 10" or "909. 6" or "16500. 00")
  text = text.replace(/(\d{2,5})\.\s+(\d{1,2})(?=\s*(?:kg|$|\n|\s))/gim, (match, intPart, decPart, offset, fullStr) => {
    const lineStart = fullStr.lastIndexOf('\n', offset) + 1;
    const beforeOnLine = fullStr.slice(lineStart, offset).trim();
    const afterMatch = fullStr.slice(offset + match.length);
    const intVal = parseInt(intPart, 10);
    const decVal = parseInt(decPart, 10);
    // Avoid collapsing serial prefixes like "01. 42.100" or "16. 42" at the start of a line
    if (intVal < MIN_BAG_WEIGHT_KG || /^\s*\./.test(afterMatch)) {
      return match;
    }
    if (beforeOnLine === '' && decPart.length === 2 && decVal >= MIN_BAG_WEIGHT_KG && decVal <= MAX_BAG_WEIGHT_KG) {
      return match;
    }
    return `${intPart}.${decPart}`;
  });

  return text;
}

const SUMMARY_STOP_REGEX = /(?:^|\s)(?:gross\s*w[ti]|bag\s*w[ti]|pack\s*w[ti]|tare\s*w[ti]|net\s*w[ti]|total\s*w[ti]|rate\s*\/?\s*qtl|gross\s*amt|net\s*amt|deductions?|actual\s*(?:no\.?\s*of\s*)?bags|total\s*(?:no\.?\s*of\s*)?bags|total\s*amount|hamali|weighmen|sweeper)\b/i;
const STRICT_FOOTER_REGEX = /(?:^|\s)(?:gross\s*w[ti]|bag\s*w[ti]|pack\s*w[ti]|tare\s*w[ti]|net\s*w[ti]|gross\s*amt|net\s*amt|deductions?)\b/i;
const HEADER_NOISE_REGEX = /(?:rate\s*\/?\s*qtl|lot\s*no|bill\s*no|receipt\s*no|voucher|date\s*[:-]|time\s*[:-]|ph(?:one)?\s*[:-]|mob(?:ile)?\s*[:-])/i;
const TABLE_HEADER_REGEX = /(?:s\.?\s*no|sl\.?\s*no|bag\s*no|quantity\s*\(?\s*kg\s*\)?)/i;

function formatWeight(intPart: string, decPart?: string): string {
  const intVal = parseInt(intPart, 10);
  let dec = decPart || '000';
  if (dec.length === 1) dec = dec + '00';
  else if (dec.length === 2) dec = dec + '0';
  else if (dec.length > 3) dec = dec.slice(0, 3);
  return `${intVal}.${dec}`;
}

function normalizeBagInteger(rawInt: string): { intPart: string; intVal: number } {
  let intPart = rawInt;
  let intVal = parseInt(intPart, 10);
  // Correct OCR noise where 38 was read as 368
  if (intVal > MAX_BAG_WEIGHT_KG && intPart.length === 3) {
    intPart = intPart[0] + intPart[2];
    intVal = parseInt(intPart, 10);
  }
  return { intPart, intVal };
}

function isValidBagWeightValue(val: number): boolean {
  return !isNaN(val) && val >= MIN_BAG_WEIGHT_KG && val <= MAX_BAG_WEIGHT_KG;
}

/**
 * Removes date/time tokens (e.g. 05/12/2026, 05-12-26, 18:45) so they are never
 * mistaken for serial-weight pairs.
 */
function stripDatesAndTimes(line: string): string {
  return line
    .replace(/\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b/g, ' ')
    .replace(/\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?\b/gi, ' ');
}

/**
 * Slices out the bag-weight table body, stopping before summary/footer blocks
 * like Gross wt, Bag wt, Pack wt, Net wt, Rate/Qtl, Gross Amt, DEDUCTIONS, Total.
 */
function extractBagTableLines(cleaned: string): string[] {
  const lines = cleaned.split('\n');
  const bodyLines: string[] = [];
  let sawTableHeader = false;
  let sawBagLikeRow = false;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;

    if (TABLE_HEADER_REGEX.test(line)) {
      sawTableHeader = true;
      continue;
    }

    if (STRICT_FOOTER_REGEX.test(line)) {
      break;
    }

    if (SUMMARY_STOP_REGEX.test(line)) {
      if (sawBagLikeRow || sawTableHeader) {
        break;
      }
      continue;
    }

    if (HEADER_NOISE_REGEX.test(line)) {
      continue;
    }

    if (/\b\d{1,3}\b/.test(line)) {
      // Track once we begin seeing numeric lines after headers
      if (/(?:^|\s)0*[1-9]\d{0,2}\s*(?:[).:\-\]}|>|]|\s+)\s*\d{2}/.test(line) || /\b\d{2}\.\d{1,3}\b/.test(line)) {
        sawBagLikeRow = true;
      }
    }

    bodyLines.push(line);
  }

  return bodyLines;
}

/**
 * Parses numbers and identifies bag weights from text.
 * Supports two-column thermal/dot-matrix slips (S.No on left, Quantity on right),
 * inline serials (01) 42.100), and single digital scale displays.
 */
export function extractWeightsFromText(text: string): {
  primary: string;
  candidates: string[];
  all: string[];
  totalBagsDetected?: number;
  reportedGrossWeight?: number;
  reportedNetWeight?: number;
  calculatedGrossWeight?: number;
  isReceiptSlip: boolean;
} {
  const cleaned = cleanOcrText(text);

  // 1. Detect Total / Actual No of Bags if printed on receipt
  let totalBagsDetected: number | undefined;
  const bagsMatch = cleaned.match(/(?:TOTAL|ACTUAL)\s*(?:NO\.?\s*OF\s*)?BAGS\s*[:\-=]?\s*(\d{1,3})/i);
  if (bagsMatch) {
    const parsedBags = parseInt(bagsMatch[1], 10);
    if (parsedBags >= 1 && parsedBags <= 300) {
      totalBagsDetected = parsedBags;
    }
  }

  // 2. Detect Reported Gross & Net Weight on receipt (e.g. "Gross wt: 909.600")
  let reportedGrossWeight: number | undefined;
  const grossMatch = cleaned.match(/Gross\s*w[ti]\s*[:\-=]?\s*(\d{2,5})(?:[.,\s]\s*(\d{1,3}))?/i);
  if (grossMatch) {
    const intPart = grossMatch[1];
    const decPart = grossMatch[2] ? grossMatch[2].padEnd(3, '0').slice(0, 3) : '000';
    reportedGrossWeight = parseFloat(`${intPart}.${decPart}`);
  }

  let reportedNetWeight: number | undefined;
  const netMatch = cleaned.match(/(?:Net|1)\s*w[ti]\s*[:\-=]?\s*(\d{2,5})(?:[.,\s]\s*(\d{1,3}))?/i);
  if (netMatch) {
    const intPart = netMatch[1];
    const decPart = netMatch[2] ? netMatch[2].padEnd(3, '0').slice(0, 3) : '000';
    reportedNetWeight = parseFloat(`${intPart}.${decPart}`);
  }

  // 3. Isolate line-item rows (stopping before Gross wt / Bag wt / Net wt / DEDUCTIONS)
  const bodyLines = extractBagTableLines(cleaned);
  const maxAllowedSerial = totalBagsDetected ? Math.max(totalBagsDetected, 1) : 300;
  const bagMap = new Map<number, string>();
  const unmatchedLineWeights: string[] = [];

  // Row-aware serial + weight pairing:
  // Handles:
  // - Delimited: "01) 42.100", "01. 42.100", "01: 42.100", "01-42.100"
  // - Two-column space-separated on same horizontal row: "01      42.100" or "01   42.100   11   45.200"
  const pairRegex = /(?:^|\s)(?:S\.?\s*No\.?\s*)?0*([1-9]\d{0,2})(?:\s*[).:\-\]}|>|]\s*|\s+)(\d{2,3})(?:\.(\d{1,3}))?(?=\s*(?:kg)?(?:\s|$))/gi;

  for (const rawLine of bodyLines) {
    const safeLine = stripDatesAndTimes(rawLine);
    pairRegex.lastIndex = 0;
    let pm: RegExpExecArray | null;
    let matchedOnLine = false;

    while ((pm = pairRegex.exec(safeLine)) !== null) {
      const sNo = parseInt(pm[1], 10);
      const { intPart, intVal } = normalizeBagInteger(pm[2]);
      const decPart = pm[3];
      const formatted = formatWeight(intPart, decPart);
      const numericVal = parseFloat(formatted);

      if (sNo >= 1 && sNo <= maxAllowedSerial && isValidBagWeightValue(numericVal) && intVal >= MIN_BAG_WEIGHT_KG && intVal <= MAX_BAG_WEIGHT_KG) {
        matchedOnLine = true;
        // Prefer overwriting only if not already set, or keep first valid match for that serial
        if (!bagMap.has(sNo)) {
          bagMap.set(sNo, formatted);
        }
      }
    }

    // Track standalone decimal weights on lines whose serial number was dropped/garbled
    if (!matchedOnLine) {
      const lineWeights = safeLine.matchAll(/(?:^|[^\d.])(\d{2}\.\d{1,3})\s*(?:kg)?(?=[^\d.]|$)/gi);
      for (const wm of lineWeights) {
        const [intPart, decPart] = wm[1].split('.');
        const formatted = formatWeight(intPart, decPart);
        if (isValidBagWeightValue(parseFloat(formatted))) {
          unmatchedLineWeights.push(formatted);
        }
      }
    }
  }

  // 4. Column-split fallback:
  // When Tesseract outputs wide two-column slips vertically (all S.No lines, then all Quantity lines)
  if (bagMap.size < 2) {
    const standaloneSerials: number[] = [];
    const decimalWeights: string[] = [];

    for (const rawLine of bodyLines) {
      const safeLine = stripDatesAndTimes(rawLine);

      // Pure serial lines like "01", "02)", "03."
      const serialOnly = safeLine.match(/^\s*0*([1-9]\d{0,2})\s*[).:]?\s*$/);
      if (serialOnly) {
        const sNo = parseInt(serialOnly[1], 10);
        if (sNo >= 1 && sNo <= maxAllowedSerial) {
          standaloneSerials.push(sNo);
          continue;
        }
      }

      // Decimal weights in valid bag range (15.000 - 70.000)
      const weightMatches = safeLine.matchAll(/(?:^|[^\d.])(\d{2}\.\d{1,3})\s*(?:kg)?(?=[^\d.]|$)/gi);
      for (const wm of weightMatches) {
        const [intPart, decPart] = wm[1].split('.');
        const formatted = formatWeight(intPart, decPart);
        const val = parseFloat(formatted);
        if (isValidBagWeightValue(val)) {
          decimalWeights.push(formatted);
        }
      }
    }

    if (decimalWeights.length >= 2 && (standaloneSerials.length >= 2 || totalBagsDetected)) {
      const targetLen = totalBagsDetected
        ? Math.min(totalBagsDetected, decimalWeights.length)
        : Math.min(standaloneSerials.length || decimalWeights.length, decimalWeights.length);

      for (let i = 0; i < targetLen; i++) {
        const sNo = standaloneSerials[i] && standaloneSerials[i] <= maxAllowedSerial
          ? standaloneSerials[i]
          : i + 1;
        if (!bagMap.has(sNo)) {
          bagMap.set(sNo, decimalWeights[i]);
        }
      }
    }
  }

  // 5. Filter outlier serials if totalBagsDetected was not explicitly printed
  if (bagMap.size >= 2) {
    const sortedKeys = Array.from(bagMap.keys()).sort((a, b) => a - b);

    if (!totalBagsDetected && sortedKeys.length >= 2) {
      // Drop isolated high outliers caused by stray numbers (e.g. 1..20 plus a stray 63)
      const prunedKeys: number[] = [];
      for (const k of sortedKeys) {
        if (prunedKeys.length === 0) {
          prunedKeys.push(k);
        } else {
          const prev = prunedKeys[prunedKeys.length - 1];
          if (k - prev <= 5) {
            prunedKeys.push(k);
          } else {
            bagMap.delete(k);
          }
        }
      }
    }

    const validKeys = Array.from(bagMap.keys()).sort((a, b) => a - b);
    const maxSNo = validKeys.length > 0 ? validKeys[validKeys.length - 1] : 0;
    const bagsCount = totalBagsDetected && totalBagsDetected >= maxSNo ? totalBagsDetected : maxSNo;

    // Recover missing serial slots using unmatched decimal weights from lines where serial was missed/garbled
    const missingSerials: number[] = [];
    for (let i = 1; i <= bagsCount; i++) {
      if (!bagMap.has(i)) {
        missingSerials.push(i);
      }
    }
    if (missingSerials.length > 0 && unmatchedLineWeights.length > 0) {
      const recoverCount = Math.min(missingSerials.length, unmatchedLineWeights.length);
      for (let idx = 0; idx < recoverCount; idx++) {
        bagMap.set(missingSerials[idx], unmatchedLineWeights[idx]);
      }
    }

    const slipBags: string[] = [];

    for (let i = 1; i <= bagsCount; i++) {
      if (bagMap.has(i)) {
        slipBags.push(bagMap.get(i)!);
      } else {
        slipBags.push('00.000');
      }
    }

    let calculatedGross = slipBags.reduce((sum, w) => sum + (parseFloat(w) || 0), 0);
    calculatedGross = Math.round(calculatedGross * 1000) / 1000;

    // Reconciliation Check:
    // If exactly 1 bag was missed (00.000) and reportedGrossWeight is known, auto-calculate the missing bag
    const firstZeroIdx = slipBags.indexOf('00.000');
    const lastZeroIdx = slipBags.lastIndexOf('00.000');
    if (firstZeroIdx !== -1 && firstZeroIdx === lastZeroIdx && reportedGrossWeight && reportedGrossWeight > 0) {
      const otherBagsSum = slipBags.reduce((sum, w, idx) => idx === firstZeroIdx ? sum : sum + (parseFloat(w) || 0), 0);
      const diff = reportedGrossWeight - otherBagsSum;
      if (diff >= MIN_BAG_WEIGHT_KG && diff <= MAX_BAG_WEIGHT_KG) {
        slipBags[firstZeroIdx] = (Math.round(diff * 10) / 10).toFixed(3);
        calculatedGross = reportedGrossWeight;
      }
    }

    return {
      primary: slipBags[0] || '',
      candidates: Array.from(bagMap.values()),
      all: slipBags,
      totalBagsDetected: totalBagsDetected ?? bagsCount,
      reportedGrossWeight,
      reportedNetWeight,
      calculatedGrossWeight: calculatedGross,
      isReceiptSlip: true
    };
  }

  // 6. Fallback: Sequential weights (ideal for single digital scale displays or unnumbered weight lists)
  const sequentialWeights: string[] = [];
  for (const rawLine of bodyLines) {
    const safeLine = stripDatesAndTimes(rawLine);
    const lineRegex = /(?:^|[^\d.])(\d{2,3}(?:\.\d{1,3})?)\s*(?:kg)?(?=[^\d.]|$)/gi;
    let lm: RegExpExecArray | null;
    while ((lm = lineRegex.exec(safeLine)) !== null) {
      const [intPart, decPart] = lm[1].split('.');
      const formatted = formatWeight(intPart, decPart);
      const val = parseFloat(formatted);
      if (isValidBagWeightValue(val)) {
        sequentialWeights.push(formatted);
      }
    }
  }

  const slicedWeights = totalBagsDetected && sequentialWeights.length > totalBagsDetected
    ? sequentialWeights.slice(0, totalBagsDetected)
    : sequentialWeights;
  const calcGross = slicedWeights.reduce((sum, w) => sum + (parseFloat(w) || 0), 0);

  return {
    primary: slicedWeights[0] || '',
    candidates: Array.from(new Set(slicedWeights)),
    all: slicedWeights,
    totalBagsDetected: totalBagsDetected ?? (slicedWeights.length > 0 ? slicedWeights.length : undefined),
    reportedGrossWeight,
    reportedNetWeight,
    calculatedGrossWeight: Math.round(calcGross * 1000) / 1000,
    isReceiptSlip: slicedWeights.length >= 2
  };
}

interface TesseractWorkerLike {
  recognize: (image: string) => Promise<{ data?: { text?: string } }>;
  setParameters?: (params: Record<string, string>) => Promise<unknown>;
  terminate: () => Promise<unknown>;
}

interface TesseractModuleLike {
  createWorker: (lang?: string) => Promise<TesseractWorkerLike>;
}

type WindowWithTesseract = Window & {
  Tesseract?: TesseractModuleLike;
};

let cdnTesseractPromise: Promise<TesseractModuleLike> | null = null;

async function loadTesseractModule(): Promise<TesseractModuleLike> {
  try {
    const mod = (await import('tesseract.js')) as unknown as Partial<TesseractModuleLike> & {
      default?: Partial<TesseractModuleLike>;
    };
    if (mod && typeof mod.createWorker === 'function') {
      return mod as TesseractModuleLike;
    }
    if (mod?.default && typeof mod.default.createWorker === 'function') {
      return mod.default as TesseractModuleLike;
    }
  } catch (bundleErr) {
    console.warn('Bundled tesseract.js import failed, attempting CDN fallback:', bundleErr);
  }

  if (typeof window === 'undefined' || typeof document === 'undefined') {
    throw new Error('OCR engine unavailable: bundled tesseract.js failed to load.');
  }

  const win = window as WindowWithTesseract;
  if (win.Tesseract && typeof win.Tesseract.createWorker === 'function') {
    return win.Tesseract;
  }

  if (typeof navigator !== 'undefined' && !navigator.onLine) {
    throw new Error('OCR engine unavailable offline and bundled tesseract.js could not be loaded.');
  }

  if (!cdnTesseractPromise) {
    cdnTesseractPromise = new Promise<TesseractModuleLike>((resolve, reject) => {
      const script = document.createElement('script');
      script.src = 'https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js';
      script.async = true;
      script.onload = () => {
        if (win.Tesseract && typeof win.Tesseract.createWorker === 'function') {
          resolve(win.Tesseract);
        } else {
          cdnTesseractPromise = null;
          reject(new Error('Tesseract CDN loaded without createWorker API.'));
        }
      };
      script.onerror = () => {
        cdnTesseractPromise = null;
        reject(new Error('Failed to load Tesseract OCR engine from CDN.'));
      };
      document.head.appendChild(script);
    });
  }

  return cdnTesseractPromise;
}

/**
 * Runs OCR on an image (dataUrl or canvas) to extract bag weights from scale or receipt.
 * Uses bundled tesseract.js with CDN fallback and surfaces explicit errors instead of failing silently.
 */
export async function extractWeightsFromImage(
  imageDataUrl: string,
  onProgress?: (status: string, percent: number) => void
): Promise<OcrExtractionResult> {
  let detectedText = '';
  let ocrError: string | undefined;
  let worker: TesseractWorkerLike | null = null;

  try {
    if (onProgress) onProgress('Initializing OCR engine...', 15);
    const tesseract = await loadTesseractModule();

    if (onProgress) onProgress('Enhancing image clarity...', 20);
    const ocrReadyImage = await preprocessImageForOcr(imageDataUrl);

    if (onProgress) onProgress('Loading recognition model...', 35);
    worker = await tesseract.createWorker('eng');
    if (typeof worker.setParameters === 'function') {
      try {
        await worker.setParameters({ preserve_interword_spaces: '1' });
      } catch {
        // ignore if unsupported by fallback CDN version
      }
    }

    if (onProgress) onProgress('Scanning receipt for serial weights...', 60);
    const res = await worker.recognize(ocrReadyImage);
    detectedText = res?.data?.text || '';

    if (onProgress) onProgress('Finalizing bag analysis...', 90);
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err || 'Unknown OCR error');
    console.error('Tesseract OCR failure:', err);
    ocrError = `OCR failed: ${message}`;
  } finally {
    if (worker && typeof worker.terminate === 'function') {
      try {
        await worker.terminate();
      } catch {
        // ignore termination cleanup error
      }
    }
  }

  if (onProgress) onProgress(ocrError ? 'OCR failed' : 'Completed!', 100);

  const trimmedRaw = detectedText.trim();
  if (!ocrError && !trimmedRaw) {
    ocrError = 'No readable text detected in this image. Please retake a clearer, well-lit photo or enter weights manually.';
  }

  const parsed = extractWeightsFromText(detectedText);

  if (!ocrError && parsed.all.length === 0 && !parsed.primary && parsed.candidates.length === 0) {
    ocrError = 'Text was read, but no valid bag weights (15–70 kg) were recognized. Check the Raw OCR Text below or enter manually.';
  }

  console.info('[OCR Diagnostic]', {
    error: ocrError,
    rawLength: trimmedRaw.length,
    totalBagsDetected: parsed.totalBagsDetected,
    reportedGrossWeight: parsed.reportedGrossWeight,
    extractedCount: parsed.all.length
  });

  return {
    primaryWeight: parsed.primary,
    candidates: parsed.candidates,
    allWeights: parsed.all,
    totalBagsDetected: parsed.totalBagsDetected,
    reportedGrossWeight: parsed.reportedGrossWeight,
    reportedNetWeight: parsed.reportedNetWeight,
    calculatedGrossWeight: parsed.calculatedGrossWeight,
    rawText: trimmedRaw,
    isReceiptSlip: parsed.isReceiptSlip,
    error: ocrError
  };
}
