var builder = WebApplication.CreateBuilder(args);

builder.Services.AddControllersWithViews();

// Python (FastAPI) servisine bağlanan HttpClient
builder.Services.AddHttpClient("py", c =>
{
    c.BaseAddress = new Uri(builder.Configuration["PythonApi:BaseUrl"] ?? "http://127.0.0.1:8000");
    c.Timeout = TimeSpan.FromSeconds(60);   // video işleme birkaç saniye sürebilir
});

var app = builder.Build();

if (!app.Environment.IsDevelopment())
{
    app.UseExceptionHandler("/Home/Error");
    app.UseHsts();
}

app.UseRouting();
app.UseAuthorization();
app.MapStaticAssets();

app.MapControllers();
app.MapControllerRoute(
    name: "default",
    pattern: "{controller=Home}/{action=Index}/{id?}")
    .WithStaticAssets();

app.Run();