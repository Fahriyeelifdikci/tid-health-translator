using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc;

namespace TidWeb.Controllers;

[ApiController]
[Route("api")]
public class ApiController : ControllerBase
{
    private readonly HttpClient _py;

    public ApiController(IHttpClientFactory factory) => _py = factory.CreateClient("py");

    [HttpPost("predict")]
    [RequestSizeLimit(50_000_000)]
    public async Task<IActionResult> Predict(IFormFile video)
    {
        if (video is null || video.Length == 0)
            return BadRequest(new { mesaj = "Video seçilmedi." });

        using var form = new MultipartFormDataContent();
        var content = new StreamContent(video.OpenReadStream());
        content.Headers.ContentType = new MediaTypeHeaderValue(video.ContentType ?? "video/mp4");
        form.Add(content, "video", video.FileName);
        return await Forward(() => _py.PostAsync("/predict", form));
    }

    [HttpPost("sentence")]
    public Task<IActionResult> Sentence([FromBody] JsonElement body) => ForwardJson("/sentence", body);

    [HttpPost("agent")]
    public Task<IActionResult> Agent([FromBody] JsonElement body) => ForwardJson("/agent", body);

    private Task<IActionResult> ForwardJson(string path, JsonElement body) =>
        Forward(() => _py.PostAsync(path, new StringContent(body.GetRawText(), Encoding.UTF8, "application/json")));

    private async Task<IActionResult> Forward(Func<Task<HttpResponseMessage>> call)
    {
        try
        {
            var resp = await call();
            var text = await resp.Content.ReadAsStringAsync();
            return new ContentResult
            {
                Content = text,
                ContentType = "application/json; charset=utf-8",
                StatusCode = (int)resp.StatusCode
            };
        }
        catch (HttpRequestException)
        {
            return StatusCode(503, new { mesaj = "Python servisine ulaşılamadı. uvicorn çalışıyor mu?" });
        }
    }
}