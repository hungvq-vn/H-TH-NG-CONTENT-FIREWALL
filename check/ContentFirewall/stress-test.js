const axios = require('axios');

// URL API cần test
const URL = 'http://localhost:3000/api/v1/moderate/check-comment';
// Câu này đã được Cache trong server chưa, nếu đã được Cache thì thời gian phản hồi sẽ nhanh hơn rất nhiều so với khi chưa được Cache
const PAYLOAD = { text: 'You are stupid and I hate you' };

async function runStressTest() {
  console.log(' Bắt đầu Stress Test với 100 Request đồng thời...');

  const startTime = Date.now();

  // Tạo mảng chứa 100 cái Promise (Lời hứa sẽ gửi request)
  const requests = [];
  for (let i = 0; i < 100; i++) {
    requests.push(axios.post(URL, PAYLOAD));
  }

  try {
    // Promise.all: Bắn 100 yêu cầu cùng lúc và chờ tất cả hoàn thành
    await Promise.all(requests);

    const endTime = Date.now();
    const duration = endTime - startTime;

    console.log(' Hoàn thành 100 requests!');
    console.log(`Tổng thời gian: ${duration} ms`);
    console.log(` Tốc độ trung bình (RPS): ${100 / (duration / 1000)} req/s`);
    console.log('------------------------------------------------');
    console.log('Nếu thời gian < 500ms -> CACHE HOẠT ĐỘNG TỐT');
    console.log('Nếu thời gian > 10,000ms -> CACHE CHƯA HOẠT ĐỘNG');
  } catch (error) {
    console.error(' Test thất bại:', error.message);
  }
}

runStressTest();

// file này cũng không rõ lắm , đại khái mình sẽ chạy nó để xem thời gian phản hồi của API khi có 100 request đồng thời, nếu thời gian phản hồi nhanh thì có thể là do cache đang hoạt động tốt, còn nếu thời gian phản hồi lâu thì có thể là do cache chưa hoạt động hoặc có vấn đề gì đó.
