
from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('upload/', views.upload, name='upload'),
    path('sample/<int:pk>/', views.detail, name='detail'),
    path('api/predict/', views.api_predict, name='api_predict'),
    path('api/record/', views.api_record, name='api_record')
]
