import express from 'express';
import path from 'path';
import dotenv from 'dotenv';
import { GoogleGenAI, Type } from '@google/genai';
import { createServer as createViteServer } from 'vite';

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json({ limit: '20mb' }));

// Helper for Gemini AI client initialization
function getGenAI() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    console.warn('GEMINI_API_KEY is not set in environment.');
  }
  return new GoogleGenAI({
    apiKey: apiKey || '',
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

// Resilient Gemini Generator with fast failover and multi-tier model fallback
// gemini-flash-latest and gemini-3.1-flash-lite provide high throughput when gemini-3.7-flash experiences peak demand
const DEFAULT_MODELS = ["gemini-3.1-flash-lite"];

async function callGeminiWithRetry(params: {
  contents: any;
  config?: any;
  preferredModel?: string;
}) {
  const ai = getGenAI();
  const candidateModels = params.preferredModel
    ? [params.preferredModel, ...DEFAULT_MODELS.filter((m) => m !== params.preferredModel)]
    : DEFAULT_MODELS;

  let lastError: any = null;

  for (const model of candidateModels) {
    let retries = 0;
    let delayMs = 300;

    while (retries >= 0) {
      try {
        const response = await ai.models.generateContent({
          model,
          contents: params.contents,
          config: params.config,
        });

        if (response && response.text) {
          return { text: response.text, modelUsed: model };
        }
        return { text: '', modelUsed: model };
      } catch (err: any) {
        lastError = err;
        const errMsg = String(err?.message || err?.error?.message || err || '').toLowerCase();
        const errStatus = String(err?.status || err?.error?.status || '').toLowerCase();
        const rawCode = err?.status ?? err?.code ?? err?.error?.code;
        const errCode = typeof rawCode === 'number' ? rawCode : Number(rawCode) || 0;

        const isTransient =
          errCode === 503 ||
          errCode === 429 ||
          errCode === 500 ||
          errStatus === 'unavailable' ||
          errStatus === 'resource_exhausted' ||
          errMsg.includes('high demand') ||
          errMsg.includes('overloaded') ||
          errMsg.includes('spikes in demand') ||
          errMsg.includes('try again later') ||
          errMsg.includes('rate limit') ||
          errMsg.includes('quota') ||
          errMsg.includes('503') ||
          errMsg.includes('429');

        if (isTransient && retries > 0) {
          console.info(`[Gemini Info] Model ${model} is experiencing high demand. Quickly trying fallback model or retrying...`);
          await new Promise((resolve) => setTimeout(resolve, delayMs));
          retries--;
        } else {
          console.info(`[Gemini Fallback] Switching to next fallback model from ${model}...`);
          break; // Switch immediately to next model in list
        }
      }
    }
  }

  throw lastError || new Error('ระบบ AI กำลังมีผู้ใช้งานจำนวนมาก กรุณาลองใหม่อีกครั้ง');
}

// Helper to safely parse JSON from Gemini response
function safeParseJson(rawText: string): any {
  if (!rawText) return {};
  let cleaned = rawText.trim();
  // Strip markdown code fences if present
  cleaned = cleaned.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/i, '').trim();
  return JSON.parse(cleaned);
}

// Health Check API
app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', timestamp: new Date().toISOString() });
});

// 1. AI Technician Diagnosis Endpoint (Multimodal: Photo + Symptom Text + Category)
app.post('/api/gemini/diagnose', async (req, res) => {
  try {
    const { category, equipmentName, location, symptom, imageBase64, mimeType } = req.body;

    const systemInstruction = `คุณคือผู้เชี่ยวชาญด้านวิศวกรรมอาคารและหัวหน้าช่างอาวุโส (Chief Building Engineer & Senior Technician Advisor) 
มีความชำนาญสูงในระบบอาคารสูง คอนโดมิเนียม โรงแรม และอาคารสำนักงาน ได้แก่:
1. ระบบไฟฟ้ากำลัง (High/Low Voltage, Transformer, MDB, DB, Capacitor Bank, Generator)
2. ระบบสุขาภิบาลและปั๊มน้ำ (Booster Pump, Transfer Pump, Submersible Pump, บำบัดน้ำเสีย)
3. ระบบปรับอากาศและระบายอากาศ (Chiller, Cooling Tower, AHU, FCU, VRV/VRF, Split Type)
4. ระบบป้องกันอัคคีภัย (Fire Alarm, Smoke Detector, Fire Pump, Sprinkler, Fire Hydrant)
5. ระบบลิฟต์และบันไดเลื่อน (Elevator, Escalator, Hoistway, Safety Gear)
6. โครงสร้าง งานสถาปัตย์ ประปารั่วซึม และงานอาคารทั่วไป

หน้าที่ของคุณคือ: วิเคราะห์สาเหตุของปัญหา แนะนำขั้นตอนความปลอดภัย (Safety & LOTO) แนะนำวิธีตรวจเช็คและซ่อมแซมอย่างเป็นลำดับขั้นตอน เครื่องมือและอะไหล่ที่ต้องใช้ เพื่อให้ช่างอาคารทำงานได้อย่างถูกต้องและปลอดภัยสูงสุด`;

    const promptText = `
หมวดหมู่งาน: ${category || 'ทั่วไป'}
ชื่ออุปกรณ์/จุดเกิดเหตุ: ${equipmentName || 'ไม่ระบุ'}
ตำแหน่ง/ชั้น/ห้อง: ${location || 'ไม่ระบุ'}
อาการผิดปกติ/รายละเอียดปัญหา: ${symptom}

กรุณาวิเคราะห์ปัญหาอย่างละเอียด เป็นภาษาไทยที่ชัดเจน เป็นมืออาชีพ และตอบเป็นโครงสร้าง JSON ตามที่กำหนด`;

    const contentsParts: any[] = [];

    if (imageBase64 && mimeType) {
      contentsParts.push({
        inlineData: {
          data: imageBase64.replace(/^data:image\/[a-zA-Z]+;base64,/, ''),
          mimeType: mimeType,
        },
      });
    }

    contentsParts.push({ text: promptText });

    const response = await callGeminiWithRetry({
      contents: { parts: contentsParts },
      config: {
        systemInstruction,
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            diagnosisSummary: {
              type: Type.STRING,
              description: 'สรุปการวินิจฉัยและวิเคราะห์ปัญหาเบื้องต้นใน 1-2 ประโยค',
            },
            severity: {
              type: Type.STRING,
              description: 'ระดับความรุนแรง: critical (วิกฤต/ฉุกเฉิน), high (สูง), medium (ปานกลาง), low (ต่ำ)',
            },
            safetyWarning: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'ข้อควรระวังด้านความปลอดภัยและมาตรการป้องกันก่อนเริ่มงาน เช่น LOTO, ตัดไฟ, สวม PPE',
            },
            possibleCauses: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  cause: { type: Type.STRING, description: 'สาเหตุที่เป็นไปได้' },
                  probability: { type: Type.STRING, description: 'โอกาสเกิด เช่น สูง (80%), ปานกลาง (50%), ต่ำ (20%)' },
                  explanation: { type: Type.STRING, description: 'คำอธิบายสาเหตุและจุดเชื่อมโยง' },
                },
                required: ['cause', 'probability', 'explanation'],
              },
              description: 'รายการสาเหตุที่เป็นไปได้',
            },
            stepByStepFix: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  step: { type: Type.INTEGER, description: 'ลำดับขั้นตอนที่' },
                  title: { type: Type.STRING, description: 'หัวข้อการดำเนินการ' },
                  instruction: { type: Type.STRING, description: 'คำแนะนำวิธีปฏิบัติอย่างละเอียด' },
                  caution: { type: Type.STRING, description: 'ข้อควรระวังเฉพาะขั้นตอนนี้' },
                },
                required: ['step', 'title', 'instruction'],
              },
              description: 'ขั้นตอนการตรวจสอบและแก้ไขทีละสเต็ป',
            },
            requiredTools: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'เครื่องมือช่างและอุปกรณ์วัดที่จำเป็น (เช่น ดิจิทัลมัลติมิเตอร์, แคลมป์มิเตอร์, ประแจเลื่อน, เกจวัดน้ำยา)',
            },
            requiredSpareParts: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'อะไหล่และวัสดุสิ้นเปลืองที่คาดว่าต้องเปลี่ยน (เช่น แมกเนติกคอนแทกเตอร์, แคปรัน, ลูกปืน, แมคคานิคอลซีล)',
            },
            estimatedTime: {
              type: Type.STRING,
              description: 'ระยะเวลาประมาณการในการซ่อมแซม (เช่น 30 นาที, 1-2 ชั่วโมง, 4 ชั่วโมง)',
            },
            ppeRequired: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'อุปกรณ์ป้องกันภัยส่วนบุคคล (PPE) ที่ต้องสวมใส่',
            },
            preventiveTips: {
              type: Type.STRING,
              description: 'คำแนะนำการบำรุงรักษาเชิงป้องกันเพื่อไม่ให้เกิดปัญหาซ้ำ',
            },
          },
          required: [
            'diagnosisSummary',
            'severity',
            'safetyWarning',
            'possibleCauses',
            'stepByStepFix',
            'requiredTools',
            'requiredSpareParts',
            'estimatedTime',
            'ppeRequired',
            'preventiveTips',
          ],
        },
      },
    });

    const parsedData = safeParseJson(response.text);
    res.json({ success: true, data: parsedData, modelUsed: response.modelUsed });
  } catch (error: any) {
    console.error('Error in /api/gemini/diagnose:', error);
    res.status(500).json({
      success: false,
      error: error.message || 'ไม่สามารถประมวลผลการวินิจฉัยได้ในขณะนี้ กรุณาลองใหม่อีกครั้ง',
    });
  }
});

// 2. AI Preventive Maintenance (PM) Checklist Generator
app.post('/api/gemini/generate-pm', async (req, res) => {
  try {
    const { equipmentType, modelName, location, frequency } = req.body;

    const promptText = `สร้างรายการตรวจสอบและบำรุงรักษาเชิงป้องกัน (PM Checklist) สำหรับอุปกรณ์วิศวกรรมอาคาร:
ประเภทอุปกรณ์: ${equipmentType}
รุ่น/ยี่ห้อ: ${modelName || 'มาตรฐาน'}
ตำแหน่งติดตั้ง: ${location || 'ห้องเครื่อง'}
ความถี่ในการตรวจ: ${frequency || 'ประจำเดือน (Monthly)'}

สร้างรายการเช็คลิสต์ที่ครอบคลุม ถูกต้องตามมาตรฐานวิศวกรรม และใช้งานได้จริง`;

    const response = await callGeminiWithRetry({
      contents: promptText,
      config: {
        systemInstruction: 'คุณคือวิศวกรผู้เชี่ยวชาญด้านงานบำรุงรักษาเชิงป้องกัน (PM) ประจำอาคารสูงและโรงงาน ให้บริการจัดทำตารางและเช็คลิสต์ตรวจสภาพเครื่องจักร',
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            equipmentTitle: { type: Type.STRING, description: 'ชื่ออุปกรณ์และรหัสระบบ' },
            frequency: { type: Type.STRING, description: 'ความถี่รอบการตรวจ' },
            estimatedHours: { type: Type.STRING, description: 'เวลาที่ใช้ในการตรวจ' },
            safetyRules: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'ข้อกำหนดความปลอดภัยก่อนเข้าทำ PM',
            },
            items: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  itemNo: { type: Type.INTEGER },
                  category: { type: Type.STRING, description: 'หมวดตรวจ เช่น ตรวจเชิงกายภาพ, ระบบไฟฟ้า, การหล่อลื่น, แรงดัน/อุณหภูมิ' },
                  task: { type: Type.STRING, description: 'หัวข้อการตรวจสอบ' },
                  standardCriteria: { type: Type.STRING, description: 'เกณฑ์มาตรฐานที่ยอมรับได้ (Standard Criteria)' },
                  method: { type: Type.STRING, description: 'วิธีการตรวจ เช่น ใช้ตามอง, สัมผัส, มัลติมิเตอร์, ปืนวัดอุณหภูมิ' },
                  unit: { type: Type.STRING, description: 'หน่วยวัดถ้ามี เช่น Volt, Amp, Bar, °C, หรือ Pass/Fail' },
                },
                required: ['itemNo', 'category', 'task', 'standardCriteria', 'method'],
              },
            },
          },
          required: ['equipmentTitle', 'frequency', 'estimatedHours', 'safetyRules', 'items'],
        },
      },
    });

    const parsed = safeParseJson(response.text);
    res.json({ success: true, data: parsed, modelUsed: response.modelUsed });
  } catch (error: any) {
    console.error('Error in /api/gemini/generate-pm:', error);
    res.status(500).json({ success: false, error: error.message || 'ไม่สามารถสร้าง PM Checklist ได้ในขณะนี้' });
  }
});

// 3. AI Utility Meter & Anomaly Analysis
app.post('/api/gemini/analyze-meter', async (req, res) => {
  try {
    const { meterType, previousReading, currentReading, periodDays, historyReadings, buildingDetails } = req.body;

    const promptText = `
ประเภทมิเตอร์: ${meterType} (เช่น ไฟฟ้า MDB kWh, น้ำประปา m³, แก๊ส, Chiller Ton-hr)
ค่าอ่านรอบก่อน: ${previousReading}
ค่าอ่านรอบปัจจุบัน: ${currentReading}
ระยะเวลารอบจด: ${periodDays || 30} วัน
ประวัติการใช้งานก่อนหน้า: ${JSON.stringify(historyReadings || [])}
ข้อมูลอาคาร: ${buildingDetails || 'อาคารสำนักงานและคอนโด 20 ชั้น'}

วิเคราะห์ปริมาณการใช้ ตรวจจับความผิดปกติ (Anomaly Detection) เช่น น้ำรั่วซึม ปั๊มทำงานไม่หยุด ไฟฟ้ารั่ว เฟสไม่สมดุล หรือค่าพุ่งผิดปกติ`;

    const response = await callGeminiWithRetry({
      contents: promptText,
      config: {
        systemInstruction: 'คุณคือผู้เชี่ยวชาญการวิเคราะห์พลังงานและสาธารณูปโภคอาคาร (Building Energy & Utility Auditor)',
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            consumption: { type: Type.NUMBER, description: 'หน่วยที่ใช้ในรอบนี้' },
            status: { type: Type.STRING, description: 'ปกติ (Normal) | ผิดปกติ/สูงเกินเกณฑ์ (High Anomaly) | ต่ำผิดปกติ (Low Anomaly)' },
            anomalyRisk: { type: Type.STRING, description: 'low, medium, high, critical' },
            analysis: { type: Type.STRING, description: 'บทวิเคราะห์พฤติกรรมการใช้และเปรียบเทียบกับค่าเฉลี่ย' },
            possibleIssues: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'สาเหตุความผิดปกติที่อาจเกิดขึ้นในระบบอาคาร เช่น ท่อรั่วใต้ดิน, ถังเก็บน้ำลูกลอยเสีย, แอร์เปิดทิ้งไว้'
            },
            actionRecommendations: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'คำแนะนำการลงพื้นที่ตรวจสอบสำหรับช่าง'
            }
          },
          required: ['consumption', 'status', 'anomalyRisk', 'analysis', 'possibleIssues', 'actionRecommendations']
        }
      }
    });

    const parsed = safeParseJson(response.text);
    res.json({ success: true, data: parsed, modelUsed: response.modelUsed });
  } catch (error: any) {
    console.error('Error in /api/gemini/analyze-meter:', error);
    res.status(500).json({ success: false, error: error.message || 'ไม่สามารถวิเคราะห์มิเตอร์ได้ในขณะนี้' });
  }
});

// 4. AI Building Tech Advisor & SOP Chat Assistant
app.post('/api/gemini/advisor', async (req, res) => {
  try {
    const { question, chatHistory } = req.body;

    const systemInstruction = `คุณคือ "พี่ช่างโปร (Building Tech Pro AI)" ที่ปรึกษาอาวุโสด้านวิศวกรรมอาคาร กฎหมายควบคุมอาคาร มาตรฐาน วสท. และขั้นตอนการทำงานปลอดภัย (SOP)
ให้คำปรึกษาแก่ช่างอาคาร ช่างไฟฟ้า ช่างแอร์ ช่างประปา อย่างกระชับ ตรงประเด็น ปลอดภัย และเข้าใจง่าย
ใช้ภาษาไทยแบบช่างมืออาชีพ เป็นกันเอง พร้อมสูตรคำนวณและค่ามาตรฐานถ้าเกี่ยวข้อง`;

    let historyFormatted = '';
    if (Array.isArray(chatHistory)) {
      historyFormatted = chatHistory.map((msg: any) => `${msg.role === 'user' ? 'ช่าง' : 'พี่ช่าง AI'}: ${msg.content}`).join('\n');
    }

    const fullPrompt = `${historyFormatted ? `ประวัติการสนทนา:\n${historyFormatted}\n\n` : ''}คำถามใหม่จากช่าง: ${question}`;

    const response = await callGeminiWithRetry({
      contents: fullPrompt,
      config: {
        systemInstruction,
      },
    });

    res.json({ success: true, answer: response.text, modelUsed: response.modelUsed });
  } catch (error: any) {
    console.error('Error in /api/gemini/advisor:', error);
    res.status(500).json({ 
      success: false, 
      error: error.message || 'ระบบ AI กำลังรับคำขอจำนวนมาก กรุณากดลองใหม่อีกครั้ง' 
    });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Building Technician Assistant server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
