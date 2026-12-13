# FlowCount | Computer vision for doorway analytics

**GitHub description**

Directional people counting with YOLO11, ByteTrack and BoT-SORT, a desktop calibration tool, SQLite logging and bilingual offline reports.

**Portfolio**

FlowCount turns person tracks into entry and exit events at a calibrated doorway. A short confirmation window reduces duplicate counts near the line. The system handles brief, unambiguous tracker ID changes and lets operators inspect occupancy over time, filter crossings and export reports. On previously collected external tracks, event-level F1 reached 94.4% with ByteTrack and 95.5% with BoT-SORT. Performance on a new installation depends on the camera angle, lighting and crowd density.

**ملخص عربي**

يحوّل FlowCount مسارات الأشخاص إلى سجل دخول وخروج عند باب يحدده المستخدم. يحدّ من تكرار العد بسبب الحركة قرب الخط، ويعرض تغيّر عدد الموجودين بمرور الوقت في تقرير محلي تفاعلي. بلغ مقياس F1 على المسارات الخارجية المحفوظة 94.4% مع ByteTrack و95.5% مع BoT-SORT. يلزم تقييم مستقل لكل موقع جديد.

**Topics**

computer-vision, people-counting, yolov11, bytetrack, botsort, opencv, python, sqlite
